"""Does every row get exactly its own adapter?

  python test_multi.py                          tiny random model on the CPU
  python test_multi.py --model $MODEL_DIR       the real model with your three trained adapters

The reference is lora.py with one adapter at a time, which Phase 2 checked against Hugging Face and PEFT.
"""
import argparse
import tempfile

import torch
from transformers import AutoModelForCausalLM, Qwen2Config

from generate import generate
from lora import add_lora, load_adapter, lora_layers, save_adapter
from model import KVCache, load_model
from multi import MultiLoRA, serve
from test_model import check


def make_tiny():
    """A tiny model and three adapters with different ranks and scales."""
    path = tempfile.mkdtemp()
    AutoModelForCausalLM.from_config(Qwen2Config(
        vocab_size=1000, hidden_size=96, intermediate_size=256, num_hidden_layers=3, num_attention_heads=12,
        num_key_value_heads=2, rope_theta=1e6, rms_norm_eps=1e-6, tie_word_embeddings=True)).save_pretrained(path)
    folders = []
    for rank, alpha in [(4, 8), (8, 8), (16, 32)]:
        model = load_model(path, "cpu", torch.float32)
        add_lora(model, rank, alpha)
        for _, m in lora_layers(model):
            m.B.normal_(0, 0.1)
        folders.append(tempfile.mkdtemp())
        save_adapter(model, folders[-1], torch.float32)
    return path, folders


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model")
    p.add_argument("--adapters", nargs="+", default=["adapters/intent", "adapters/sql", "adapters/summary"])
    a = p.parse_args()
    torch.manual_seed(0)
    path, folders = (a.model, a.adapters) if a.model else make_tiny()
    device = "cuda" if a.model else "cpu"
    n, new = 40, 12
    ids = torch.randint(0, 1000, (6, n), device=device)
    slots = [1, 2, 0, 3, 1, 3]                      # rows want different adapters, and row 2 wants none
    close = lambda x, y: (x - y).abs().max().item() < 1e-3 * y.abs().max().item()

    # Reference: a fresh model for each adapter, one request at a time. float32, so a difference is a bug.
    logits, tokens = [None] * 6, [None] * 6
    for slot in range(4):
        model = load_model(path, device, torch.float32)
        if slot:
            load_adapter(model, folders[slot - 1])
        for i in (i for i in range(6) if slots[i] == slot):
            logits[i], tokens[i] = model(ids[i:i + 1]), generate(model, ids[i:i + 1], new)
        if slot == 1:                               # adapter 1 on row 1, which should have had adapter 2
            wrong = model(ids[1:2])
        del model
    logits, tokens = torch.cat(logits), torch.cat(tokens)
    check("the wrong adapter gives a visibly different answer", not close(wrong, logits[1:2]))

    model = load_model(path, device, torch.float32)
    W0 = {k: v.clone() for k, v in model.named_parameters() if "q_proj.weight" in k or "v_proj.weight" in k}
    lora = MultiLoRA(model, slots=4, max_rank=16)
    for s in (1, 2, 4):
        lora.load(s, folders[2])                    # used slots, holding a bigger adapter: load must replace all of it
    for s, folder in enumerate(folders, 1):
        lora.load(s, folder)
    clean = lambda: all(torch.equal(v, W0[k.replace(".base", "")]) for k, v in model.named_parameters()
                        if k.replace(".base", "") in W0)

    lora.use_rows(slots)
    check("mixed: every row matches its adapter running alone", close(model(ids), logits))
    cache = KVCache(model.cfg, 6, n, device, torch.float32)
    parts = [model(ids[:, :30], cache)] + [model(ids[:, i:i + 1], cache) for i in range(30, n)]
    check("mixed: still true one token at a time with the KV cache", close(torch.cat(parts, 1), logits))

    for slot in range(4):
        rows = [i for i in range(6) if slots[i] == slot]
        lora.use_one(slot)
        ok_group = close(model(ids[rows]), logits[rows])
        lora.merge(slot)
        ok_swap = close(model(ids[rows]), logits[rows])
        lora.unmerge()
        check(f"group and swap match for slot {slot}", ok_group and ok_swap)
    check("swap puts W back exactly", clean())

    for way in ("swap", "group", "mixed"):
        check(f"{way}: same generated tokens as one at a time",
              torch.equal(serve(model, lora, ids, slots, new, way), tokens))
    check("W is untouched at the end", clean())

    # Why merge() keeps a copy: swap adapters 1, 2, 3, 1, ... in and out in bf16 by adding and subtracting
    first = next(iter(lora.layers.values()))
    deltas = [(first.A[s] @ first.B[s]).T for s in (1, 2, 3)]
    W = next(iter(W0.values())).to(torch.bfloat16)
    V = W.clone()
    for swap in range(1, 301):
        d = deltas[swap % 3]
        V = ((V.float() + d).to(torch.bfloat16).float() - d).to(torch.bfloat16)
        if swap in (1, 300):
            print(f"INFO  after {swap:3d} add-and-subtract swaps in bf16, {100 * (V != W).float().mean().item():.1f}% "
                  f"of W's numbers have changed")
    print("\nAll checks passed.")


if __name__ == "__main__":
    main()
