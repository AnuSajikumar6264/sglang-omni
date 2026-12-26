# SPDX-License-Identifier: Apache-2.0
"""Stand-ins for the Qwen3-TTS speech tokenizer's codec."""

from __future__ import annotations

from types import SimpleNamespace

import torch

from sglang_omni.models.qwen3_tts.compat import compute_default_rope_parameters


def fake_codec_decoder_with_rotary() -> SimpleNamespace:
    rotary = SimpleNamespace(
        config=SimpleNamespace(rope_theta=10000.0, head_dim=8),
        rope_init_fn=compute_default_rope_parameters,
        inv_freq=torch.full((4,), torch.nan),
    )
    return SimpleNamespace(pre_transformer=SimpleNamespace(rotary_emb=rotary))
