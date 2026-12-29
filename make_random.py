"""Make many random adapters. They cost the same to serve as trained ones, but have no skill.

  python make_random.py --model $MODEL_DIR --out DIR --ranks 8 16 64 --count 32
"""
import argparse

import torch

from lora import add_lora, lora_layers, save_adapter
from model import Config, Qwen2

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--out", required=True)
p.add_argument("--ranks", type=int, nargs="+", default=[8, 16, 64])
p.add_argument("--count", type=int, default=32)
a = p.parse_args()

for rank in a.ranks:
    with torch.device("meta"):                      # only the shapes matter, so skip the 3 GB of weights
        model = Qwen2(Config.from_dir(a.model)).requires_grad_(False)
    add_lora(model, rank, 2 * rank)
    for i in range(a.count):
        torch.manual_seed(1000 * rank + i)
        for _, m in lora_layers(model):
            m.A = torch.nn.Parameter(torch.randn(m.A.shape) / m.A.shape[1] ** 0.5)
            m.B = torch.nn.Parameter(torch.randn(m.B.shape) * 1e-3)      # small, so the text stays sensible
        size = save_adapter(model, f"{a.out}/r{rank}-{i:03d}")
    print(f"rank {rank}: {a.count} adapters, {size / 1e6:.1f} MB each")
