# SPDX-License-Identifier: Apache-2.0
"""CPU loading tests for the Fun-CosyVoice3 fine-tuned backbone weights."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from sglang.srt.configs.load_config import LoadConfig
from sglang.srt.model_loader import loader as sglang_loader
from sglang.srt.models.qwen2 import Qwen2ForCausalLM
from torch import nn
from transformers import Qwen2Config

from sglang_omni.models.fun_cosyvoice3 import sglang_model


def init_backbone_stub(
    self: Qwen2ForCausalLM, config: Qwen2Config, quant_config=None, prefix: str = ""
) -> None:
    nn.Module.__init__(self)
    self.model = nn.Module()
    self.model.embed_tokens = nn.Embedding(4, config.hidden_size)


@pytest.mark.parametrize("is_cpu", [True, False])
def test_fine_tuned_weights_load_with_the_backbone_on_cpu(
    tmp_path, monkeypatch: pytest.MonkeyPatch, is_cpu: bool
) -> None:
    """The CPU engine failed at startup because llm.pt was reloaded after the load, into layers AMX had already packed."""
    blank_en = tmp_path / "CosyVoice-BlankEN"
    blank_en.mkdir()
    save_file({"model.norm.weight": torch.zeros(8)}, blank_en / "model.safetensors")
    torch.save({"llm.model.model.norm.weight": torch.ones(8)}, tmp_path / "llm.pt")
    config = Qwen2Config(hidden_size=8, architectures=["Qwen2ForCausalLM"])
    model_config = SimpleNamespace(
        model_path=str(blank_en), revision=None, hf_config=config
    )
    monkeypatch.setattr(
        sglang_model, "current_platform", SimpleNamespace(is_cpu=lambda: is_cpu)
    )
    monkeypatch.setattr(sglang_model, "get_model", lambda: model_config)
    monkeypatch.setattr(Qwen2ForCausalLM, "__init__", init_backbone_stub)
    monkeypatch.setattr(sglang_loader, "get_server_args", lambda: None)

    model = sglang_model.FunCosyVoice3SGLangModel(config)
    resolved = sglang_loader.DefaultModelLoader(LoadConfig()).resolve_model_weights(
        model_config, model
    )
    weight_files = [source.weight_files for source in resolved]

    if is_cpu:
        assert weight_files == [
            (str(blank_en / "model.safetensors"),),
            (str(tmp_path / "llm.pt"),),
        ]
    else:
        assert weight_files == [(str(blank_en / "model.safetensors"),)]
