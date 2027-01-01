# SPDX-License-Identifier: Apache-2.0
"""MOSS-Speech on Intel XPU: engine policy, paged KV limits, sampling, codec seeding and the decode graph."""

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


@pytest.mark.accelerator
@requires_xpu
@pytest.mark.parametrize("vocab_size", [TEXT_VOCAB, AUDIO_VOCAB])
@pytest.mark.parametrize(
    "params",
    [
        MossSamplingParams(repetition_penalty=1.1),
        MossSamplingParams(do_sample=True, temperature=0.6, top_p=0.95, top_k=20),
        MossSamplingParams(do_sample=True, top_p=0.9, repetition_penalty=1.1),
    ],
    ids=["greedy", "top-k", "full-vocabulary"],
)
def test_sampling_on_xpu_picks_the_tokens_cpu_picks(
    vocab_size: int, params: MossSamplingParams
) -> None:
    generator = torch.Generator().manual_seed(0)
    logits = torch.randn(4, vocab_size, generator=generator).bfloat16().float() * 4
    seen_tokens = torch.rand(4, vocab_size, generator=generator) < 0.01
    noise = (
        torch.empty(4, vocab_size).exponential_(generator=generator)
        if params.do_sample
        else None
    )

    expected = sample_tokens(logits, seen_tokens, [params] * 4, noise)
    actual = sample_tokens(
        logits.to(XPU),
        seen_tokens.to(XPU),
        [params] * 4,
        None if noise is None else noise.to(XPU),
    )

    assert actual.device.type == "xpu"
    assert actual.tolist() == expected.tolist()


@pytest.mark.accelerator
@requires_xpu
@pytest.mark.parametrize("seed", [-1, 2**63 + 7])
def test_request_generators_take_the_full_seed_range_on_xpu(seed: int) -> None:
    def draw() -> torch.Tensor:
        request = MossSpeechSGLangRequestData(effective_seed=seed)
        generator = MossSpeechModelRunner.generator_for(request, XPU)
        return torch.rand(16, generator=generator, device=XPU)

    assert torch.equal(draw(), draw())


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


@pytest.mark.accelerator
@requires_xpu
@pytest.mark.parametrize("sample_rate", [16000, 24000, 44100])
def test_speech_features_on_xpu_match_cpu(sample_rate: int) -> None:
    waveform = (
        torch.sin(torch.arange(sample_rate) * 440 * 2 * torch.pi / sample_rate) * 0.1
    ).unsqueeze(0)

    def extract_features(device: torch.device) -> torch.Tensor:
        codec = make_codec()
        codec.device = device
        encoder = codec.encoder
        codec.encoder = Mock(
            side_effect=lambda **inputs: SimpleNamespace(
                quantized_token_ids=encoder(**inputs).quantized_token_ids.to(device)
            )
        )
        codec.encode_tokens(waveform, sample_rate)
        features = codec.encoder.call_args.kwargs["input_features"]
        assert features.device.type == device.type
        assert features.dtype == torch.float32
        return features.cpu()

    torch.testing.assert_close(
        extract_features(XPU),
        extract_features(torch.device("cpu")),
        atol=1e-3,
        rtol=0,
    )


@pytest.mark.accelerator
@requires_xpu
def test_prefill_and_decode_keep_requests_and_tail_kv_independent_on_xpu() -> None:
    assert_native_request_isolation(XPU)


@pytest.mark.accelerator
@requires_xpu
def test_the_engine_loads_the_checkpoint_and_replays_decode_graphs_on_xpu(
    tmp_path: Path,
) -> None:
    process = multiprocessing.get_context("spawn").Process(
        target=run_decode_graph, args=(tmp_path,)
    )
    process.start()
    try:
        process.join(timeout=180)
        assert process.exitcode == 0
    finally:
        if process.is_alive():
            process.kill()
            process.join()
        else:
            pass
        process.close()


def decode_batch(
    order: list[int], length: int, device: torch.device
) -> tuple[ForwardBatch, list[SchedulerRequest]]:
    requests = [
        SchedulerRequest(
            request_id=f"request-{index}",
            data=MossSpeechSGLangRequestData(
                prompt_rows=torch.tensor([[3, AUDIO_PAD]]),
                mode=MODE_AUDIO if index % 2 else MODE_TEXT,
                output_rows=[
                    (MODALITY_PAD, index) if index % 2 else (index + 3, AUDIO_PAD)
                ],
            ),
        )
        for index in order
    ]
    batch_size = len(order)
    batch = ForwardBatch(
        forward_mode=ForwardMode.DECODE,
        batch_size=batch_size,
        input_ids=torch.zeros(batch_size, dtype=torch.long, device=device),
        req_pool_indices=torch.tensor(order, device=device) + 1,
        seq_lens=torch.full(
            (batch_size,), length + 1, dtype=torch.int32, device=device
        ),
        seq_lens_cpu=torch.full((batch_size,), length + 1, dtype=torch.int32),
        out_cache_loc=(torch.tensor(order, device=device) + 1) * PAGE_TOKENS + length,
        seq_lens_sum=batch_size * (length + 1),
        positions=torch.full((batch_size,), length, device=device),
        rids=[request.request_id for request in requests],
        capture_hidden_mode=CaptureHiddenMode.NULL,
    )
    return batch, requests


def run_decode_graph(tmp_path: Path) -> None:
    """The engine publishes a process-wide runtime, so it needs its own process."""
    config = MossSpeechConfig(
        vocab_size=TEXT_VOCAB,
        audio_vocab_size=AUDIO_VOCAB,
        modality_pad_token_id=MODALITY_PAD,
        hidden_size=128,
        intermediate_size=256,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=64,
        num_shared_layers=2,
        num_modality_layers=1,
        num_hidden_layers=3,
        architectures=["MossSpeechForCausalLM"],
    )
    config.save_pretrained(tmp_path)
    generator = torch.Generator().manual_seed(184)
    weights = dict(checkpoint_weights(config))
    for name, tensor in weights.items():
        if "norm.weight" in name:
            tensor.fill_(1.0)
        else:
            tensor.normal_(std=0.02, generator=generator)
    save_file(weights, str(tmp_path / "model.safetensors"))
    scheduler = create_ar_engine_executor(
        str(tmp_path),
        gpu_id=0,
        total_gpu_memory_fraction=0.2,
        server_args_overrides={
            "max_running_requests": 4,
            "max_total_tokens": 8 * PAGE_TOKENS,
            "skip_tokenizer_init": True,
        },
    )
    try:
        runner = scheduler.model_runner
        backend_runner = runner.tp_worker.model_runner
        model = backend_runner.model
        graph = backend_runner.decode_cuda_graph_runner
        assert isinstance(backend_runner.attn_backend, XPUAttentionBackend)
        assert {
            (parameter.device.type, parameter.dtype) for parameter in model.parameters()
        } == {("xpu", torch.bfloat16)}
        assert torch.equal(
            model.audio_lm_head.weight[:AUDIO_VOCAB].cpu(),
            weights["audio_lm_head.weight"],
        )
        device = model.embed_tokens.weight.device
        request_pool = backend_runner.req_to_token_pool
        for index in range(4):
            request_pool.req_to_token[index + 1, :PAGE_TOKENS] = (
                torch.arange(PAGE_TOKENS, device=device) + (index + 1) * PAGE_TOKENS
            )
        cache_generator = torch.Generator(device=device).manual_seed(185)
        kv_pool = backend_runner.token_to_kv_pool
        for layer_index in model.attention_layer_ids():
            for buffer in (
                kv_pool.get_key_buffer(layer_index),
                kv_pool.get_value_buffer(layer_index),
            ):
                assert buffer.device.type == "xpu" and buffer.dtype == torch.bfloat16
                buffer.normal_(std=0.1, generator=cache_generator)
        with torch.inference_mode():
            for order in ([0, 1, 2, 3], [3, 1, 0], [1]):
                batch, requests = decode_batch(order, 2, device)
                runner.before_decode(batch, None, requests)
                with patch.object(graph, "execute", wraps=graph.execute) as replay:
                    captured = backend_runner.forward(batch)
                replay.assert_called_once()
                captured_text = captured.logits_output.text_logits[: len(order)].clone()
                captured_audio = captured.logits_output.audio_logits[
                    : len(order)
                ].clone()
                with patch.object(backend_runner, "decode_cuda_graph_runner", None):
                    eager = backend_runner.forward(batch)
                assert not eager.can_run_graph
                for replayed, expected in (
                    (captured_text, eager.logits_output.text_logits),
                    (captured_audio, eager.logits_output.audio_logits),
                ):
                    torch.testing.assert_close(replayed, expected, atol=1e-3, rtol=1e-2)
                runner.sample_next_token_ids(
                    captured.logits_output, batch, None, requests
                )
                for request in requests:
                    text_token, audio_token = request.data.output_rows[-1]
                    assert (text_token == MODALITY_PAD) == (
                        request.data.mode == MODE_AUDIO
                    )
                    assert 0 <= audio_token <= config.eosp_token_id
    finally:
        scheduler.stop()
