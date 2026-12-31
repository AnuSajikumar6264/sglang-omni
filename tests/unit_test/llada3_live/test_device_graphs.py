# SPDX-License-Identifier: Apache-2.0
"""Accelerator parity for the Talker workers, attention kernels and the audio tower."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from sglang_omni.models.llada3_live import audio
from sglang_omni.models.llada3_live.audio import AudioConfig, StreamingAudio
from sglang_omni.models.llada3_live.config import SAMPLES_PER_BLOCK
from sglang_omni.models.llada3_live.talker.checkpoint import TALKER_PAST
from sglang_omni.models.llada3_live.talker.graphs import attend
from sglang_omni.models.llada3_live.talker.mtp_batch import BatchStage
from sglang_omni.models.llada3_live.talker.mtp_sglang import SRTTalker
from sglang_omni.models.llada3_live.talker.runtime import MTPRuntime
from sglang_omni.models.llada3_live.talker.streaming import compact_kv
from tests.unit_test.fixtures.accelerator import (
    assert_replay_matches_eager,
    require_device_streams,
)

TALKER_DEVICES = frozenset({"cuda", "xpu"})
HEAD_COUNT = 2
HEAD_DIM = 4


class CacheAverage(torch.nn.Module):
    def forward(
        self,
        input_embeds: torch.Tensor,
        attention_bias: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        *past: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        token = input_embeds.view(-1, HEAD_COUNT, 1, HEAD_DIM)
        present = [
            torch.cat((cache, token * (index + 1)), 2)
            for index, cache in enumerate(past)
        ]
        visible = (attention_bias == 0).float().transpose(-1, -2)
        hidden = sum((cache * visible).sum(2) for cache in present)
        return hidden * rope_cos.squeeze(-1), hidden + rope_sin.squeeze(-1), *present


def talker_step(cache_length: int, device: torch.device) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(cache_length)

    def draw(*shape: int) -> torch.Tensor:
        return torch.randn(shape, generator=generator).to(device)

    values = dict(
        input_embeds=draw(1, 1, HEAD_COUNT * HEAD_DIM),
        attention_bias=torch.zeros(1, 1, 1, cache_length + 1, device=device),
        rope_cos=draw(1, 1, 1, 1),
        rope_sin=draw(1, 1, 1, 1),
    )
    values.update(
        (name, draw(1, HEAD_COUNT, cache_length, HEAD_DIM)) for name in TALKER_PAST
    )
    return values


@pytest.mark.accelerator
@pytest.mark.parametrize("compact", [False, True])
def test_worker_replay_matches_eager_for_concurrent_replies(compact: bool) -> None:
    device = require_device_streams(TALKER_DEVICES)
    stage = BatchStage("talker", CacheAverage(), 2, device)
    steps = [talker_step(cache_length, device) for cache_length in (5, 90)]
    try:
        with torch.inference_mode():
            eager = [stage.execute(step) for step in steps]
        stage.run(steps[0])
        stage.warm(compact)
        captured = {id(entry.graph) for entry in stage.entries.values()}
        assert len(captured) == (2 if compact else 8)
        with ThreadPoolExecutor(2) as callers:
            replayed = list(callers.map(stage.run, steps))
    finally:
        stage.stop()
    for expected, result in zip(eager, replayed, strict=True):
        assert result.keys() == expected.keys()
        for name in expected:
            torch.testing.assert_close(result[name], expected[name])


@pytest.mark.accelerator
def test_srt_decode_attention_ignores_left_padding() -> None:
    device = require_device_streams(TALKER_DEVICES)
    generator = torch.Generator().manual_seed(0)
    query = torch.randn(2, 16, 1, 128, generator=generator).to(device)
    key, value = torch.randn(2, 2, 8, 70, 128, generator=generator).to(device)
    bias = torch.zeros(2, 1, 1, 70, device=device)
    bias[0, ..., :40] = -1e4
    talker = SRTTalker({})
    attended = talker.attention(query, key, value, talker.prepare_mask(bias), 128, 2)
    query, key, value = (x.bfloat16().float() for x in (query, key, value))
    torch.testing.assert_close(
        attended.float(), attend(query, key, value, bias, 128, 2), atol=0.02, rtol=0
    )


@pytest.mark.accelerator
@pytest.mark.parametrize("layout", ["half", "interleaved"])
def test_compacted_cache_matches_cpu(layout: str) -> None:
    device = require_device_streams(TALKER_DEVICES)
    generator = torch.Generator().manual_seed(0)
    cache = [torch.randn(1, 8, 40, 128, generator=generator) for _ in range(4)]
    prefix = [layer.to(device) for layer in cache]
    compacted = compact_kv(prefix, 10, 25, layout)
    for expected, result in zip(compact_kv(cache, 10, 25, layout), compacted):
        torch.testing.assert_close(result.cpu(), expected)
    for before, after in zip(cache, prefix):
        assert torch.equal(after.cpu(), before)


@pytest.fixture
def audio_config(tmp_path: Path) -> AudioConfig:
    config = AudioConfig(
        d_model=32,
        num_mel_bins=128,
        encoder_layers=2,
        encoder_attention_heads=4,
        encoder_ffn_dim=64,
        adapter_hidden_dim=48,
        adapter_output_dim=24,
        downsample_hidden_size=8,
    )
    torch.manual_seed(0)
    weights = {
        f"thinker.audio_encoder.{name}": value
        for name, value in audio.LLaDA3LiveAudioEncoder(config).state_dict().items()
    }
    weights.update(
        (f"thinker.multi_modal_projector.{name}", value)
        for name, value in audio.LLaDA3LiveMultiModalProjector(config)
        .state_dict()
        .items()
    )
    save_file(weights, tmp_path / "model.safetensors")
    return config


@pytest.mark.accelerator
def test_audio_graphs_match_eager_across_the_left_context(
    tmp_path: Path, audio_config: AudioConfig
) -> None:
    device = require_device_streams(TALKER_DEVICES)
    graphed = StreamingAudio(tmp_path, audio_config, str(device), capture=True)
    eager = StreamingAudio(tmp_path, audio_config, str(device), capture=False)
    assert set(graphed.graphs) == set(range(1, 10)) and not eager.graphs
    noise = np.random.default_rng(0)
    histories = deque(maxlen=8), deque(maxlen=8)
    for _ in range(10):
        pcm = noise.integers(-9000, 9000, SAMPLES_PER_BLOCK, np.int16).tobytes()
        replayed = graphed.encode(pcm, histories[0])
        assert_replay_matches_eager(replayed, eager.encode(pcm, histories[1]), device)


def test_audio_stays_eager_without_a_graph_backend(
    tmp_path: Path, audio_config: AudioConfig
) -> None:
    tower = StreamingAudio(tmp_path, audio_config, "cpu", capture=True)
    assert not tower.graphs
    rows = tower.encode(bytes(2 * SAMPLES_PER_BLOCK), deque(maxlen=8))
    assert rows.shape == (5, audio_config.adapter_output_dim)


def test_talker_rejects_a_device_without_srt_kernels(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="NVIDIA or Intel GPU"):
        MTPRuntime(tmp_path, torch.device("cpu"), 1)
