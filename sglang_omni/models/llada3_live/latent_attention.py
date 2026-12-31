# SPDX-License-Identifier: Apache-2.0
"""Extend attention for short duplex units, whose query heads all share one latent key."""

from itertools import pairwise

import torch
from sglang.kernels.ops.attention.extend_attention import extend_attention_fwd

MAX_MATRIX_EXTEND_TOKENS = 64


def extend_latent_attention(
    q_extend: torch.Tensor,
    k_extend: torch.Tensor,
    v_extend: torch.Tensor,
    o_extend: torch.Tensor,
    k_buffer: torch.Tensor,
    v_buffer: torch.Tensor,
    qo_indptr: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_indices: torch.Tensor,
    custom_mask: torch.Tensor | None,
    is_causal: bool,
    mask_indptr: torch.Tensor | None,
    max_len_extend: int,
    k_scale: float,
    v_scale: float,
    sm_scale: float,
    **options: torch.Tensor | list[int] | int | float | bool | None,
) -> None:
    """Read the retained prefix once per unit. The SRT kernel reads it once per query head."""
    if (
        max_len_extend > MAX_MATRIX_EXTEND_TOKENS
        or custom_mask is not None
        or k_buffer.shape[-2] != 1
    ):
        extend_attention_fwd(
            q_extend,
            k_extend,
            v_extend,
            o_extend,
            k_buffer,
            v_buffer,
            qo_indptr,
            kv_indptr,
            kv_indices,
            custom_mask,
            is_causal,
            mask_indptr,
            max_len_extend,
            k_scale,
            v_scale,
            sm_scale,
            **options,
        )
        return
    else:
        pass
    query_ranges = pairwise(qo_indptr.tolist())
    prefix_ranges = pairwise(kv_indptr.tolist())
    for (start, end), (prefix_start, prefix_end) in zip(
        query_ranges, prefix_ranges, strict=True
    ):
        slots = kv_indices[prefix_start:prefix_end]
        keys = torch.cat((k_buffer[slots], k_extend[start:end])).flatten(1).float()
        values = torch.cat((v_buffer[slots], v_extend[start:end])).flatten(1).float()
        queries = q_extend[start:end].float()
        scores = (queries.flatten(0, 1) @ keys.T).mul_(sm_scale)
        scores = scores.view(*queries.shape[:2], -1)
        future = torch.ones(
            end - start, len(keys), dtype=torch.bool, device=scores.device
        ).triu(len(slots) + 1)
        weights = scores.masked_fill_(future[:, None], -torch.inf).softmax(-1)
        attended = weights.flatten(0, 1) @ values
        o_extend[start:end] = attended.view_as(o_extend[start:end])
