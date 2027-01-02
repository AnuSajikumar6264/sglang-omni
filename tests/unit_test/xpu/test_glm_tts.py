# SPDX-License-Identifier: Apache-2.0
"""GLM-TTS on Intel XPU: reference features, sampling and decoding agree with CPU, and mel segments reuse padded vocoder widths."""

from __future__ import annotations

import json
from collections.abc import Iterator
from functools import partial
from pathlib import Path
from unittest.mock import patch

import httpx
import numpy as np
import pytest
import torch
from safetensors.torch import save_file
from torch import nn
from transformers import WhisperConfig, WhisperFeatureExtractor
from transformers.models.whisper.modeling_whisper import WhisperEncoderLayer

from sglang_omni.models.glm_tts import dit
from sglang_omni.models.glm_tts import flow as flow_module
from sglang_omni.models.glm_tts.config import (
    GlmTtsPipelineConfig,
    build_server_warmup_request,
)
from sglang_omni.models.glm_tts.constants import (
    END_OF_AUDIO,
    SPEECH_TOKEN_COUNT,
    SPEECH_TOKEN_START,
    VOCAB_SIZE,
)
from sglang_omni.models.glm_tts.flow import FlowInput, GlmTtsFlow
from sglang_omni.models.glm_tts.preprocessing import GlmTtsState
from sglang_omni.models.glm_tts.reference import GlmTtsReference
from sglang_omni.models.glm_tts.request import GlmTtsSpeechRequestValidator
from sglang_omni.models.glm_tts.sampling import HISTORY_SIZE, sample_speech
from sglang_omni.models.glm_tts.stages import synthesize_batch
from sglang_omni.modules.hift.generator import HiFTGenerator
from sglang_omni.platforms import current_platform
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.serve import launcher
from tests.unit_test.fixtures.accelerator import require_device_streams

CPU = torch.device("cpu")
PADDED_FRAMES = (8, 16)
PROMPT_TOKENS = 4
SMALL_DECODER = {
    "HiFTGenerator": partial(HiFTGenerator, base_channels=32),
    "XPU_VOCODER_FRAMES": PADDED_FRAMES,
}


def require_xpu() -> torch.device:
    return require_device_streams(frozenset({"xpu"}))


@pytest.fixture(scope="module")
def decoder_checkpoint(tmp_path_factory: pytest.TempPathFactory) -> Path:
    directory = tmp_path_factory.mktemp("glm_tts_decoder")
    (directory / "flow").mkdir()
    (directory / "hift").mkdir()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(5)
        estimator = dit.DiffusionTransformer().state_dict()
        vocoder = SMALL_DECODER["HiFTGenerator"]().state_dict()
    torch.save(
        {"model": {f"estimator.{name}": value for name, value in estimator.items()}},
        directory / "flow" / "flow.pt",
    )
    torch.save(vocoder, directory / "hift" / "hift.pt")
    return directory


@pytest.fixture(scope="module")
def xpu_flow(decoder_checkpoint: Path) -> Iterator[GlmTtsFlow]:
    device = require_xpu()
    with patch.multiple(flow_module, **SMALL_DECODER):
        yield GlmTtsFlow(str(decoder_checkpoint), device)


@pytest.fixture(scope="module")
def cpu_flow(decoder_checkpoint: Path) -> Iterator[GlmTtsFlow]:
    with patch.multiple(flow_module, **SMALL_DECODER):
        yield GlmTtsFlow(str(decoder_checkpoint), CPU)


@pytest.fixture(scope="module")
def reference_checkpoint(tmp_path_factory: pytest.TempPathFactory) -> Path:
    directory = tmp_path_factory.mktemp("glm_tts_reference")
    config = WhisperConfig(
        d_model=32,
        num_mel_bins=80,
        max_source_positions=128,
        encoder_attention_heads=4,
        encoder_ffn_dim=64,
        quantize_position=2,
        quantize_causal_block_size=8,
        pooling_kernel_size=2,
        quantize_vocab_size=64,
    )
    config.save_pretrained(directory / "speech_tokenizer")
    WhisperFeatureExtractor().save_pretrained(directory / "speech_tokenizer")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(3)
        encoder = nn.ModuleDict(
            {
                "conv1": nn.Conv1d(80, 32, 3),
                "conv2": nn.Conv1d(32, 32, 3),
                "embed_positions": nn.Embedding(128, 32),
                "layers": nn.ModuleList(WhisperEncoderLayer(config) for _ in range(2)),
                "codebook": nn.Embedding(64, 32),
            }
        )
    save_file(
        {
            f"model.encoder.{name}": value
            for name, value in encoder.state_dict().items()
        },
        directory / "speech_tokenizer" / "model.safetensors",
    )
    (directory / "frontend").mkdir()
    (directory / "frontend" / "campplus.onnx").touch()
    return directory


def load_reference(directory: Path, device: torch.device) -> GlmTtsReference:
    with patch("onnxruntime.InferenceSession") as session:
        session.return_value.get_inputs.return_value[0].name = "features"
        session.return_value.run.return_value = [np.ones((1, 192), dtype=np.float32)]
        return GlmTtsReference(str(directory), device)


def voice(tokens: int, seed: int = 0) -> FlowInput:
    generator = torch.Generator().manual_seed(seed)
    return FlowInput(
        torch.randint(0, SPEECH_TOKEN_COUNT, (tokens,), generator=generator),
        torch.randint(0, SPEECH_TOKEN_COUNT, (PROMPT_TOKENS,), generator=generator),
        torch.randn(2 * PROMPT_TOKENS, 80, generator=generator) - 4,
        torch.randn(192, generator=generator),
    )


@pytest.mark.accelerator
def test_checkpoint_loads_on_xpu_in_fp32(
    xpu_flow: GlmTtsFlow, cpu_flow: GlmTtsFlow
) -> None:
    for name in ("estimator", "vocoder"):
        expected = getattr(cpu_flow, name).state_dict()
        loaded = getattr(xpu_flow, name).state_dict()
        assert loaded.keys() == expected.keys()
        for key, value in loaded.items():
            assert value.device.type == "xpu"
            assert value.dtype == torch.float32
            torch.testing.assert_close(value.cpu(), expected[key])


@pytest.mark.accelerator
@pytest.mark.parametrize("channels", [1, 2])
@pytest.mark.parametrize("sample_rate", [16000, 24000, 44100])
def test_reference_features_match_cpu(
    reference_checkpoint: Path, channels: int, sample_rate: int
) -> None:
    device = require_xpu()
    generator = torch.Generator().manual_seed(1)
    waveform = 0.1 * torch.randn(channels, sample_rate, generator=generator)
    on_xpu = load_reference(reference_checkpoint, device)
    on_cpu = load_reference(reference_checkpoint, CPU)
    assert {value.device.type for value in on_xpu.encoder.state_dict().values()} == {
        "xpu"
    }
    codes, mel, _ = on_xpu.encode(waveform, sample_rate)
    expected_codes, expected_mel, _ = on_cpu.encode(waveform, sample_rate)
    assert torch.equal(codes, expected_codes)
    torch.testing.assert_close(mel, expected_mel, rtol=1e-3, atol=1e-3)
    np.testing.assert_allclose(
        on_xpu.speaker.run.call_args.args[1]["features"],
        on_cpu.speaker.run.call_args.args[1]["features"],
        atol=1e-2,
    )


@pytest.mark.accelerator
@pytest.mark.parametrize("padded", [False, True])
def test_transformer_matches_cpu(
    xpu_flow: GlmTtsFlow, cpu_flow: GlmTtsFlow, padded: bool
) -> None:
    generator = torch.Generator().manual_seed(2)
    features = torch.randn(2, 33, 672, generator=generator)
    speakers = torch.randn(2, 192, generator=generator)
    valid = torch.ones(2, 33, dtype=torch.bool)
    valid[1, 20:] = False

    def velocity(flow: GlmTtsFlow) -> torch.Tensor:
        cosine, sine = flow.estimator.rotary_embed(33)
        return flow.estimator(
            features.to(flow.device),
            torch.full((2,), 0.3, device=flow.device),
            speakers.to(flow.device),
            cosine,
            sine,
            valid.to(flow.device) if padded else None,
        ).cpu()

    actual, expected = velocity(xpu_flow), velocity(cpu_flow)
    if padded:
        actual, expected = actual[valid], expected[valid]
    else:
        pass
    torch.testing.assert_close(actual, expected, rtol=1e-3, atol=1e-3)


@pytest.mark.accelerator
@pytest.mark.parametrize(
    ("frames", "width"), [(1, 8), (2, 8), (8, 8), (9, 16), (15, 16), (18, 18)]
)
def test_padded_vocoder_matches_unpadded(
    xpu_flow: GlmTtsFlow, frames: int, width: int
) -> None:
    generator = torch.Generator().manual_seed(frames)
    mel = (torch.randn(1, 80, frames, generator=generator) - 4).to(xpu_flow.device)
    vocoder = xpu_flow.vocoder
    with patch.object(
        vocoder.conv_pre, "forward", wraps=vocoder.conv_pre.forward
    ) as convolution:
        xpu_flow.noise_generator.manual_seed(7)
        actual, _ = vocoder(mel)
    with patch.object(vocoder, "decode_body", xpu_flow.vocoder_body):
        xpu_flow.noise_generator.manual_seed(7)
        expected, _ = vocoder(mel)
    assert [call.args[0].size(-1) for call in convolution.call_args_list] == [width]
    assert actual.shape == (1, frames * 480)
    assert actual.abs().max() > 0
    torch.testing.assert_close(actual, expected, rtol=1e-3, atol=1e-4)


@pytest.mark.accelerator
def test_building_vocoder_kernels_keeps_the_noise_sequence(
    decoder_checkpoint: Path, xpu_flow: GlmTtsFlow
) -> None:
    with patch.multiple(flow_module, **SMALL_DECODER):
        fresh = GlmTtsFlow(str(decoder_checkpoint), xpu_flow.device)
    seeded = torch.Generator(device=xpu_flow.device).manual_seed(
        flow_module.FLOW_NOISE_SEED
    )
    assert torch.equal(fresh.noise_generator.get_state(), seeded.get_state())


@pytest.mark.accelerator
def test_speaker_and_prompt_condition_the_mel(xpu_flow: GlmTtsFlow) -> None:
    item = voice(6)
    other = voice(6, seed=1)

    def mel(changed: FlowInput) -> torch.Tensor:
        xpu_flow.noise_generator.manual_seed(7)
        return xpu_flow.predict_mel(*changed)

    original = mel(item)
    assert torch.allclose(mel(item), original, atol=1e-4)
    for swapped in (
        FlowInput(*item[:3], other.speaker_embedding),
        FlowInput(*item[:2], other.prompt_mel, item.speaker_embedding),
    ):
        assert (mel(swapped) - original).abs().max() > 1e-3


@pytest.mark.accelerator
def test_segments_join_into_host_waveforms(xpu_flow: GlmTtsFlow) -> None:
    payloads = []
    for index, segments in enumerate(([2, 5], [3])):
        item = voice(1, seed=index)
        codes = [list(range(length)) for length in segments]
        state = GlmTtsState(
            prompt_codes=item.prompt_tokens,
            prompt_mel=item.prompt_mel,
            speaker_embedding=item.speaker_embedding,
            previous_codes=codes[:-1],
            speech_codes=codes[-1],
        )
        payloads.append(StagePayload(str(index), OmniRequest("text"), state.to_dict()))
    results = synthesize_batch(payloads, xpu_flow)
    for result, tokens in zip(results, (7, 3), strict=True):
        waveform = np.frombuffer(result.data["audio_waveform"], dtype=np.float32)
        assert waveform.shape == (tokens * 960,)
        assert np.isfinite(waveform).all()
        assert np.abs(waveform).max() > 0


@pytest.mark.accelerator
def test_sampler_keeps_row_limits_on_xpu() -> None:
    device = require_xpu()
    rows = 16
    logits = torch.full((rows, VOCAB_SIZE), -20.0, dtype=torch.bfloat16, device=device)
    logits[:, 2] = 40
    logits[:, END_OF_AUDIO] = 30
    favorites = torch.arange(rows, device=device) * 2000
    logits[torch.arange(rows, device=device), SPEECH_TOKEN_START + favorites] = 20
    can_stop = torch.arange(rows, device=device) % 2 == 0
    history = torch.full((rows, HISTORY_SIZE), -1, device=device)
    expected = torch.where(can_stop, END_OF_AUDIO, SPEECH_TOKEN_START + favorites)
    for _ in range(50):
        sampled = sample_speech(logits, history, can_stop)
        assert sampled.device.type == "xpu"
        assert torch.equal(sampled, expected)


def test_only_xpu_warms_up_the_server() -> None:
    factory = GlmTtsPipelineConfig.server_warmup_request_factory
    assert (factory is not None) is current_platform.is_xpu()


@pytest.mark.asyncio
async def test_speech_api_accepts_the_posted_warmup_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pipeline = GlmTtsPipelineConfig(model_path="zai-org/GLM-TTS")
    validator = GlmTtsSpeechRequestValidator(
        default_model="zai-org/GLM-TTS",
        required_speech_reference_count=pipeline.required_speech_reference_count,
        speech_reference_text_required=pipeline.speech_reference_text_required,
        supported_speech_fields=pipeline.supported_speech_fields,
    )
    accepted = []

    def respond(request: httpx.Request) -> httpx.Response:
        accepted.append(validator.parse_generation_request(json.loads(request.content)))
        return httpx.Response(200)

    monkeypatch.setattr(
        launcher.httpx,
        "AsyncClient",
        partial(httpx.AsyncClient, transport=httpx.MockTransport(respond)),
    )

    class Server:
        should_exit = False

    assert await launcher.send_warmup_requests(
        Server(),
        base_url="http://127.0.0.1:8000",
        requests=[build_server_warmup_request(pipeline)],
        timeout_s=5,
    )
    assert len(accepted) == 1
