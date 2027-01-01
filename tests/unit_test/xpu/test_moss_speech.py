# SPDX-License-Identifier: Apache-2.0
"""MOSS-Speech on Intel XPU: engine policy."""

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
