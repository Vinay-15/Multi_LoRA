"""LoRA from scratch: the layer, plus saving and loading in the standard PEFT file format.

    output = W x  +  scale * B (A x)          scale = alpha / rank

W is the original matrix and stays frozen. Only the two thin matrices A and B are trained.
For q_proj at rank 16: W is 1536 x 1536 = 2.4M numbers, A and B together are 49K.
"""
import json
import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file


class LoRALinear(nn.Module):
    """Wraps an existing nn.Linear and adds the A, B side path."""

    def __init__(self, base, rank, alpha):
        super().__init__()
        self.base = base                                                    # W, frozen
        self.scale = alpha / rank
        dev = base.weight.device
        # Trained in float32: updates are tiny and bf16 would round many of them away.
        self.A = nn.Parameter(torch.empty(rank, base.in_features, device=dev))        # squeeze: D -> r
        self.B = nn.Parameter(torch.zeros(base.out_features, rank, device=dev))       # expand:  r -> out
        # A starts random and B starts at zero. So B(Ax) = 0 and training begins from exactly the
        # base model. If A were zero too, both gradients would be zero and nothing would ever learn.
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x):
        side = F.linear(F.linear(x.to(self.A.dtype), self.A), self.B)       # A first: x shrinks to r numbers
        return self.base(x) + (self.scale * side).to(x.dtype)


def add_lora(model, rank=16, alpha=32, targets=("q_proj", "v_proj")):
    """Replace the target projections in every layer. Returns the trainable parameters."""
    model.lora_config = {"r": rank, "lora_alpha": alpha, "target_modules": list(targets)}
    for layer in model.layers:
        for name in targets:
            parent = layer.self_attn if hasattr(layer.self_attn, name) else layer.mlp
            setattr(parent, name, LoRALinear(getattr(parent, name), rank, alpha))
    return [p for p in model.parameters() if p.requires_grad]               # the base is frozen


def lora_layers(model):
    """Yield (name used in PEFT files, layer)."""
    for name, m in model.named_modules():
        if isinstance(m, LoRALinear):
            yield f"base_model.model.model.{name}", m


def save_adapter(model, path, dtype=torch.bfloat16):
    os.makedirs(path, exist_ok=True)
    tensors = {}
    for name, m in lora_layers(model):
        tensors[f"{name}.lora_A.weight"] = m.A.detach().to("cpu", dtype).contiguous()
        tensors[f"{name}.lora_B.weight"] = m.B.detach().to("cpu", dtype).contiguous()
    save_file(tensors, os.path.join(path, "adapter_model.safetensors"), metadata={"format": "pt"})
    config = {"peft_type": "LORA", "task_type": "CAUSAL_LM", "bias": "none", "lora_dropout": 0.0,
              "base_model_name_or_path": "Qwen/Qwen2.5-1.5B-Instruct", "inference_mode": True,
              **model.lora_config}
    with open(os.path.join(path, "adapter_config.json"), "w") as f:
        json.dump(config, f, indent=2)
    return sum(t.nbytes for t in tensors.values())


def load_adapter(model, path):
    """Add LoRA layers to a base model and fill them from a saved adapter."""
    with open(os.path.join(path, "adapter_config.json")) as f:
        cfg = json.load(f)
    add_lora(model, cfg["r"], cfg["lora_alpha"], cfg["target_modules"])
    tensors = load_file(os.path.join(path, "adapter_model.safetensors"))
    dtype, dev = model.embed_tokens.weight.dtype, model.embed_tokens.weight.device
    for name, m in lora_layers(model):
        for part in ("A", "B"):
            t = tensors.pop(f"{name}.lora_{part}.weight")
            assert t.shape == getattr(m, part).shape, f"{name}: {t.shape}"
            setattr(m, part, nn.Parameter(t.to(dev, dtype), requires_grad=False))
    assert not tensors, f"unused tensors in {path}: {list(tensors)[:3]}"
    return model
