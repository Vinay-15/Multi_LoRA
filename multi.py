"""Many LoRA adapters on one base model. Three ways to use them:

  swap    merge(slot):     add one adapter into W itself, run its users, put W back
  group   use_one(slot):   W stays clean, and the whole batch uses one adapter
  mixed   use_rows(slots): every row of the batch uses its own adapter

All adapters sit on the GPU in numbered slots. Slot 0 is all zeros, which means "just the base model".
"""
import json
import os

import torch
import torch.nn as nn
from safetensors.torch import load_file

from generate import generate


class MultiLoRALinear(nn.Module):
    """Wraps one nn.Linear (q_proj or v_proj). N = slots, r = rank, D = input size."""

    def __init__(self, base, slots, rank):
        super().__init__()
        self.base = base
        kw = dict(device=base.weight.device, dtype=base.weight.dtype)
        # Every adapter stacked in one tensor. Stored sideways compared with lora.py, so x @ A @ B works.
        self.A = torch.zeros(slots + 1, base.in_features, rank, **kw)       # [N, D, r]
        self.B = torch.zeros(slots + 1, rank, base.out_features, **kw)      # [N, r, out], scale included
        self.a = self.b = None                                              # what the current batch uses
        self.clean_W = None                                                 # copy of W while one is merged

    def forward(self, x):                                                   # x [B, T, D]
        y = self.base(x)
        if self.a is None:                                                  # base model, or merged into W
            return y
        if self.a.dim() == 2:                                               # group: one A, B for all rows
            return torch.addmm(y.flatten(0, 1), x.flatten(0, 1) @ self.a, self.b).view_as(y)
        # Mixed: bmm multiplies row 0 by its own A, row 1 by its own A, ... in ONE GPU operation.
        return torch.baddbmm(y, torch.bmm(x, self.a), self.b)               # y + (x A) B, row by row


class MultiLoRA:
    """Puts slots into a model and switches between the three ways."""

    def __init__(self, model, slots, max_rank, targets=("q_proj", "v_proj")):
        self.layers, self.max_rank, self.targets = {}, max_rank, set(targets)
        for i, layer in enumerate(model.layers):
            for name in targets:
                m = MultiLoRALinear(getattr(layer.self_attn, name), slots, max_rank)
                setattr(layer.self_attn, name, m)
                self.layers[f"base_model.model.model.layers.{i}.self_attn.{name}"] = m
        self.merged = False

    def bytes(self):
        return sum(m.A.nbytes + m.B.nbytes for m in self.layers.values())

    def load(self, slot, path):
        """Read an adapter file into a slot."""
        assert slot > 0, "slot 0 is the base model"
        with open(os.path.join(path, "adapter_config.json")) as f:
            cfg = json.load(f)
        r, scale = cfg["r"], cfg["lora_alpha"] / cfg["r"]
        assert r <= self.max_rank, f"{path} has rank {r}, but the slots hold at most {self.max_rank}"
        assert set(cfg["target_modules"]) == self.targets, f"{path} targets {cfg['target_modules']}"
        t = load_file(os.path.join(path, "adapter_model.safetensors"))
        for name, m in self.layers.items():
            # A smaller rank leaves the rest of the slot at zero, so different ranks can share a batch.
            m.A[slot].zero_()[:, :r] = t[f"{name}.lora_A.weight"].T.to(m.A)
            m.B[slot].zero_()[:r] = (scale * t[f"{name}.lora_B.weight"].float()).T.to(m.B)

    # ---- the three ways
    def use_none(self):
        for m in self.layers.values():
            m.a = m.b = None

    def use_one(self, slot):
        """Group: the whole batch uses this slot."""
        assert not self.merged, "unmerge first"
        for m in self.layers.values():
            m.a, m.b = m.A[slot], m.B[slot]

    def use_rows(self, slots):
        """Mixed: row i of the batch uses slots[i]. Picked once here, then reused for every token."""
        assert not self.merged, "unmerge first"
        idx = torch.as_tensor(slots, device=next(iter(self.layers.values())).A.device)
        for m in self.layers.values():
            m.a, m.b = m.A[idx], m.B[idx]                                   # [B, D, r] and [B, r, out]

    def merge(self, slot):
        """Swap in: W = W + A B. After this the adapter costs nothing per token."""
        self.unmerge()
        self.use_none()
        for m in self.layers.values():
            W = m.base.weight
            if m.clean_W is None:
                m.clean_W = W.clone()
            # Add in float32 and round once at the end. bf16 keeps only about 3 digits.
            W.copy_(m.clean_W.float() + (m.A[slot].float() @ m.B[slot].float()).T)
        self.merged = True

    def unmerge(self):
        """Swap out. Copy the saved W back: subtracting would leave rounding errors (see test_multi.py)."""
        if self.merged:
            for m in self.layers.values():
                m.base.weight.copy_(m.clean_W)
            self.merged = False


@torch.inference_mode()
def serve(model, lora, ids, slots, max_new, way, run=generate):
    """Answer every row of ids, where row i wants adapter slots[i]. Returns [B, max_new]."""
    if way == "base":                           # ignore the adapters: the best we could hope for
        lora.use_none()
        return run(model, ids, max_new)
    if way == "mixed":                          # everyone together
        lora.use_rows(slots)
        return run(model, ids, max_new)

    out = torch.empty(len(slots), max_new, dtype=torch.long, device=ids.device)
    for slot in sorted(set(slots)):             # one adapter after another
        rows = [i for i, s in enumerate(slots) if s == slot]
        lora.merge(slot) if way == "swap" else lora.use_one(slot)
        out[rows] = run(model, ids[rows], max_new)
    lora.unmerge()
    return out
