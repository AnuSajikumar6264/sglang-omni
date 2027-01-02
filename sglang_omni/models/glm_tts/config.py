# SPDX-License-Identifier: Apache-2.0
"""Serve a GLM-TTS checkpoint through the speech API."""

import base64
from typing import ClassVar, Self

from pydantic import model_validator

from sglang_omni.config import (
    EngineArgs,
    EngineStageConfig,
    PipelineConfig,
    StageConfig,
)
from sglang_omni.platforms import current_platform
from sglang_omni.serve.protocol import CreateSpeechRequest
from sglang_omni.serve.server_warmup import WARMUP_MAX_TOKENS, warmup_tone_wav_bytes

FACTORIES = "sglang_omni.models.glm_tts.stages"


class GlmTtsPipelineConfig(PipelineConfig):
    architecture: ClassVar[str] = "GlmTtsForConditionalGeneration"
    requires_model_capabilities: ClassVar[bool] = True
    speech_request_validator_factory: ClassVar[str] = (
        "sglang_omni.models.glm_tts.request.GlmTtsSpeechRequestValidator"
    )
    required_speech_reference_count: ClassVar[int] = 1
    speech_reference_text_required: ClassVar[bool] = True
    supported_speech_fields: ClassVar[frozenset[str]] = frozenset(
        {
            "model",
            "input",
            "voice",
            "response_format",
            "sample_rate",
            "speed",
            "stream",
            "references",
            "ref_audio",
            "ref_text",
            "max_new_tokens",
        }
    )
    # The first request on XPU builds the kernels of all three stages, about 8 s on Arc Pro B60.
    server_warmup_request_factory: ClassVar[str | None] = (
        "sglang_omni.models.glm_tts.config.build_server_warmup_request"
        if current_platform.is_xpu()
        else None
    )
    stage_config_types: ClassVar[dict[str, type[StageConfig]]] = {
        "tts_engine": EngineStageConfig
    }

    stages: list[StageConfig] = [
        StageConfig(
            name="preprocessing",
            process="preprocessing",
            gpu_memory_fraction=0.20,
            factory_path=f"{FACTORIES}.create_preprocessing_executor",
            gpu=0,
            next="tts_engine",
        ),
        EngineStageConfig(
            name="tts_engine",
            process="tts_engine",
            gpu_memory_fraction=0.60,
            factory_path=f"{FACTORIES}.create_engine_executor",
            engine=EngineArgs(kv_cache_bytes=2 * 1024**3),
            gpu=0,
            next=["tts_engine", "vocoder"],
            route_fn=f"{FACTORIES}.next_segment",
        ),
        StageConfig(
            name="vocoder",
            process="vocoder",
            gpu_memory_fraction=0.20,
            factory_path=f"{FACTORIES}.create_vocoder_executor",
            gpu=0,
            terminal=True,
        ),
    ]

    @model_validator(mode="after")
    def validate_single_rank(self) -> Self:
        if any(stage.tp_size != 1 for stage in self.stages):
            raise ValueError("GLM-TTS supports tp_size=1 only")
        else:
            return self

    def supports_uploaded_voice_references(self) -> bool:
        return True

    def requires_uploaded_voice_for_named_voice(self) -> bool:
        return True


def build_server_warmup_request(
    pipeline_config: GlmTtsPipelineConfig,
) -> CreateSpeechRequest:
    """One short cloning request through the reference encoder, Llama and decoder."""
    tone = base64.b64encode(warmup_tone_wav_bytes()).decode("ascii")
    return CreateSpeechRequest(
        input="The server reads this sentence to itself once before it reports ready.",
        ref_audio=f"data:audio/wav;base64,{tone}",
        ref_text="A short tone.",
        response_format="wav",
        max_new_tokens=WARMUP_MAX_TOKENS,
    )


EntryClass = GlmTtsPipelineConfig
