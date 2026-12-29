"""Phase 1 measurements: prefill, decode, KV cache on/off, KV memory.

  python bench.py --model $MODEL_DIR --out results/phase1.json

"best" columns are what the hardware would allow with no overhead:
  max(time to read weights and cache from memory, time to do the math)
"""
import argparse
import json
import os
import statistics as st
import time

import torch

from generate import generate, generate_no_cache
from model import Attention, KVCache, load_model


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()        # GPU work is queued; wait until it has really finished


def timed(fn):
    sync()
    t0 = time.perf_counter()
    out = fn()
    launched = time.perf_counter()      # Python has queued all the GPU work
    sync()
    return out, 1000 * (launched - t0), 1000 * (time.perf_counter() - t0)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", default="results/phase1.json")
    p.add_argument("--prompts", type=int, nargs="+", default=[128, 512, 1024, 2048, 4096])
    p.add_argument("--batches", type=int, nargs="+", default=[1, 4, 16, 32, 64, 128])
    p.add_argument("--decode-prompt", type=int, default=512)
    p.add_argument("--steps", type=int, default=64)
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--gbps", type=float, default=775, help="memory bandwidth, GB/s (A100 3g.20gb estimate)")
    p.add_argument("--tflops", type=float, default=134, help="peak bf16 TFLOPS (A100 3g.20gb estimate)")
    p.add_argument("--attn", choices=["fold", "copy"], default="fold", help="how decode shares K/V heads")
    p.add_argument("--decode-only", action="store_true")
    a = p.parse_args()
    Attention.fold_heads = a.attn == "fold"

    dev, dtype = a.device, torch.bfloat16
    model = load_model(a.model, dev, dtype)
    cfg = model.cfg
    n_params = sum(x.numel() for x in model.parameters())
    weight_bytes = 2 * n_params
    kv_per_token = cfg.num_hidden_layers * cfg.num_key_value_heads * cfg.head_dim * 2 * 2
    gpu = torch.cuda.get_device_name() if dev == "cuda" else "cpu"
    print(f"{gpu} | {n_params / 1e9:.2f}B parameters, {weight_bytes / 1e9:.2f} GB | "
          f"KV cache {kv_per_token / 1024:.0f} KB per token")
    res = {"gpu": gpu, "torch": torch.__version__, "args": vars(a),
           "prefill": [], "decode": [], "cache": {}, "memory": {}}

    def best_ms(tokens, cached_tokens):
        read = (weight_bytes + cached_tokens * kv_per_token) / (a.gbps * 1e9)
        math = 2 * n_params * tokens / (a.tflops * 1e12)
        return 1000 * max(read, math)

    def prompt(batch, length):
        return torch.randint(0, 1000, (batch, length), device=dev)

    def new_cache(batch, length):
        return KVCache(cfg, batch, length, dev, dtype)

    generate(model, prompt(1, 64), 16)      # warm-up

    print(f"\nattention: {a.attn}")
    if not a.decode_only:
        print("\n1. Prefill, one request\n  prompt   TTFT ms   best ms")
    for T in [] if a.decode_only else a.prompts:
        ids = prompt(1, T)
        model(ids, new_cache(1, T), last_only=True)
        ms = st.median(timed(lambda: model(ids, new_cache(1, T), last_only=True))[2] for _ in range(a.reps))
        res["prefill"].append({"prompt": T, "ttft_ms": ms, "best_ms": best_ms(T, 0)})
        print(f"  {T:6d} {ms:9.1f} {best_ms(T, 0):9.1f}")

    print(f"\n2. Decode after a {a.decode_prompt}-token prompt"
          "\n   batch   TPOT ms   best ms   launch ms   tokens/s")
    for B in a.batches:
        cache = new_cache(B, a.decode_prompt + a.steps)
        nxt = model(prompt(B, a.decode_prompt), cache, last_only=True)[:, -1].argmax(-1, keepdim=True)
        totals, launches = [], []
        for _ in range(a.steps):
            nxt, launch, total = timed(
                lambda: model(nxt, cache, last_only=True)[:, -1].argmax(-1, keepdim=True))
            totals.append(total)
            launches.append(launch)
        ms, launch = st.median(totals), st.median(launches)
        best = best_ms(B, B * (a.decode_prompt + a.steps // 2))
        res["decode"].append({"batch": B, "tpot_ms": ms, "best_ms": best, "launch_ms": launch,
                              "tokens_per_s": 1000 * B / ms})
        print(f"  {B:6d} {ms:9.1f} {best:9.1f} {launch:11.1f} {1000 * B / ms:10.0f}")
        del cache

    if not a.decode_only:
        print("\n3. 64 new tokens after a 512-token prompt")
        ids = prompt(1, 512)
    for name, fn in [] if a.decode_only else [("with cache", generate), ("no cache", generate_no_cache)]:
        ms = timed(lambda: fn(model, ids, 64))[2]
        res["cache"][name] = ms
        print(f"  {name:10s} {ms:8.0f} ms")

    if dev == "cuda" and not a.decode_only:
        print("\n4. KV cache memory, 32 requests x 1024 tokens")
        torch.cuda.empty_cache()
        before = torch.cuda.memory_allocated()
        cache = new_cache(32, 1024)
        got, want = torch.cuda.memory_allocated() - before, 32 * 1024 * kv_per_token
        res["memory"] = {"measured": got, "calculated": want}
        print(f"  measured {got / 1e9:.3f} GB, calculated {want / 1e9:.3f} GB ({100 * got / want - 100:+.1f}%)")

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=2)
    print(f"\nSaved {a.out}")


if __name__ == "__main__":
    main()
