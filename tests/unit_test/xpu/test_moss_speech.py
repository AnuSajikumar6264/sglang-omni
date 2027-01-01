# SPDX-License-Identifier: Apache-2.0
"""MOSS-Speech on Intel XPU: engine policy, paged KV limits and codec seeding."""

from __future__ import annotations

import multiprocessing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from safetensors.torch import save_file
from sglang.srt.layers.attention.xpu_backend import XPUAttentionBackend
from sglang.srt.model_executor.forward_batch_info import (
    CaptureHiddenMode,
    ForwardBatch,
    ForwardMode,
)

from sglang_omni import platforms
from sglang_omni.models.moss_speech import engine_builder
from sglang_omni.models.moss_speech.codec import MossSpeechCodec
from sglang_omni.models.moss_speech.engine_builder import MossSpeechEngineBuilder
from sglang_omni.models.moss_speech.fsm import MODE_AUDIO, MODE_TEXT
from sglang_omni.models.moss_speech.hf_config import MossSpeechConfig
from sglang_omni.models.moss_speech.model_runner import MossSpeechModelRunner
from sglang_omni.models.moss_speech.request_builders import (
    MossSpeechSGLangRequestData,
    MossSpeechState,
)
from sglang_omni.models.moss_speech.sampling import MossSamplingParams, sample_tokens
from sglang_omni.models.moss_speech.stages import create_ar_engine_executor
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.scheduling.types import SchedulerRequest
from tests.unit_test.fixtures.moss_speech import (
    AUDIO_PAD,
    AUDIO_VOCAB,
    MODALITY_PAD,
    TEXT_VOCAB,
    OfflineDecoder,
    audio_reference,
    make_codec,
)
from tests.unit_test.fixtures.moss_speech_model import (
    assert_native_request_isolation,
    checkpoint_weights,
)

XPU = torch.device("xpu", 0)
PAGE_TOKENS = 128
POOL_TOKENS = 150 * PAGE_TOKENS

requires_xpu = pytest.mark.skipif(
    not (hasattr(torch, "xpu") and torch.xpu.is_available()), reason="needs Intel XPU"
)


@pytest.mark.parametrize(
    ("is_xpu", "expected_backend"), [(True, "intel_xpu"), (False, "flashinfer")]
)
def test_the_default_attention_backend_follows_the_platform(
    monkeypatch: pytest.MonkeyPatch, is_xpu: bool, expected_backend: str
) -> None:
    monkeypatch.setattr(platforms.current_platform, "is_xpu", lambda: is_xpu)
    builder = MossSpeechEngineBuilder()
    builder.server_args_overrides = {"max_running_requests": 4}

    defaults = builder.generation_defaults(dtype="bfloat16")

    assert defaults["attention_backend"] == expected_backend


@pytest.mark.parametrize(
    ("is_xpu", "backend", "disable_graph", "error"),
    [
        (True, "intel_xpu", False, None),
        (True, "torch_native", True, None),
        (True, "torch_native", False, "decode graphs require intel_xpu"),
        (True, "flashinfer", True, "requires intel_xpu or torch_native"),
        (False, "flashinfer", False, None),
        (False, "torch_native", False, "decode graphs require flashinfer"),
        (False, "intel_xpu", True, "requires flashinfer or torch_native"),
    ],
)
def test_attention_backends_are_checked_against_the_platform(
    monkeypatch: pytest.MonkeyPatch,
    is_xpu: bool,
    backend: str,
    disable_graph: bool,
    error: str | None,
) -> None:
    monkeypatch.setattr(platforms.current_platform, "is_xpu", lambda: is_xpu)
    monkeypatch.setattr(
        engine_builder, "resolved_view", lambda server_args: server_args
    )
    monkeypatch.setattr(
        engine_builder, "attention_backends_of", lambda view: (backend, backend)
    )
    server_args = SimpleNamespace(disable_cuda_graph=disable_graph)

    if error is None:
        MossSpeechEngineBuilder().validate_before_infrastructure(server_args)
    else:
        with pytest.raises(ValueError, match=error):
            MossSpeechEngineBuilder().validate_before_infrastructure(server_args)


@pytest.mark.parametrize("page_size", [1, 64, PAGE_TOKENS])
def test_the_longest_accepted_request_leaves_the_page_admission_charges(
    page_size: int,
) -> None:
    runner = Mock()
    scheduler = SimpleNamespace(
        model_runner=runner,
        model_config=SimpleNamespace(context_len=40960),
        max_total_num_tokens=POOL_TOKENS,
        page_size=page_size,
    )

    MossSpeechEngineBuilder().post_scheduler_setup(scheduler, runner)

    assert scheduler.max_req_len + page_size < POOL_TOKENS
    assert scheduler.max_req_len == POOL_TOKENS - 2 * page_size
    assert scheduler.max_req_input_len == scheduler.max_req_len - 1


class DeviceNoiseDecoder(OfflineDecoder):
    def token2wav(
        self,
        token: torch.Tensor,
        uuid: str,
        *,
        prompt_token: torch.Tensor,
        prompt_feat: torch.Tensor,
        embedding: torch.Tensor,
        finalize: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        conditioning = (token, prompt_token, prompt_feat, embedding)
        assert {tensor.device.type for tensor in conditioning} == {"xpu"}
        assert torch.backends.mkldnn.deterministic
        assert not torch.backends.mkldnn.allow_tf32
        return torch.rand(1, 1920, device=token.device), prompt_feat


@pytest.mark.accelerator
@requires_xpu
def test_the_request_seed_controls_vocoder_noise_drawn_on_xpu() -> None:
    codec = make_codec()
    waveform, tokens = codec.encode_reference(audio_reference())
    codec.device = XPU
    codec.decoder = DeviceNoiseDecoder()

    def decode(seed: int) -> bytes:
        state = MossSpeechState(
            reference_waveform=waveform,
            reference_tokens=tokens,
            audio_codes=[3, 4],
            effective_seed=seed,
        )
        payload = StagePayload("reply", OmniRequest(inputs="Hello"), state.to_dict())
        return codec.decode(payload).data["audio_waveform"]

    device_state = torch.xpu.get_rng_state(XPU)
    was_deterministic = torch.backends.mkldnn.deterministic

    first, other, repeated = decode(7), decode(8), decode(7)

    assert first == repeated
    assert first != other
    assert torch.equal(torch.xpu.get_rng_state(XPU), device_state)
    assert torch.backends.mkldnn.deterministic == was_deterministic


@pytest.mark.accelerator
@requires_xpu
def test_loading_the_decoder_keeps_the_random_streams_of_every_xpu() -> None:
    def build_decoder(**options: Path | torch.device) -> torch.nn.Module:
        torch.manual_seed(0)
        return torch.nn.Identity()

    before = torch.xpu.get_rng_state_all()
    with patch(
        "sglang_omni.models.moss_speech.codec.get_class_from_dynamic_module",
        return_value=build_decoder,
    ):
        MossSpeechCodec("codec", XPU, load_decoder=True)

    for restored, original in zip(torch.xpu.get_rng_state_all(), before, strict=True):
        assert torch.equal(restored, original)
