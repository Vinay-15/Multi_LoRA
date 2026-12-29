"""Phase 3 measurements.

  python bench_multi.py --model $MODEL_DIR --random DIR --out results/phase3.json

1. 32 requests that want 1, 2, 8 or 32 different adapters: how fast does each way finish them all?
2. One decode step in detail: how long Python takes to launch it, and how long the GPU really works.
"""
import argparse
import json
import math
import os
import statistics as st
import time

import torch

from model import KVCache, load_model
from multi import MultiLoRA, serve


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def pick(logits):
    return logits[:, -1].argmax(-1, keepdim=True)


class GpuTimer:
    """Time the GPU alone.

    Normally the GPU finishes each small operation and then waits for Python to send the next one, so a
    stopwatch mostly measures Python. Here we first give the GPU a long dummy job. While it is busy, Python
    queues up the real work. The GPU then runs that work with no gaps, and we time only that stretch.
    CUDA can only queue about 1,000 operations, so the model is timed in four parts.
    """

    def __init__(self, model, parts=4, hold_ms=40):
        n = len(model.layers)
        self.cuts = [model.layers[i * n // parts] for i in range(1, parts)]
        self.x = torch.rand(4096, 4096, device="cuda")
        torch.mm(self.x, self.x)
        sync()
        t0 = time.perf_counter()
        torch.mm(self.x, self.x)
        sync()
        self.repeat = math.ceil(hold_ms / (1000 * (time.perf_counter() - t0)))

    def mark(self):
        e = torch.cuda.Event(enable_timing=True)
        e.record()
        return e

    def start(self):
        for _ in range(self.repeat):
            torch.mm(self.x, self.x)                    # the dummy job
        self.begin = self.mark()

    def stop(self):
        self.late += self.begin.query()                 # True = the dummy job ended too early
        self.spans.append((self.begin, self.mark()))

    def __call__(self, fn):
        def cut(*_):
            self.stop()
            self.start()
        self.spans, self.late = [], 0
        hooks = [layer.register_forward_pre_hook(cut) for layer in self.cuts]
        sync()
        self.start()
        out = fn()
        self.stop()
        sync()
        for h in hooks:
            h.remove()
        return out, sum(b.elapsed_time(e) for b, e in self.spans), self.late


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--random", required=True, help="folder with r8-000, r16-000, r64-000, ...")
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", default="results/phase3.json")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--adapters", type=int, nargs="+", default=[1, 2, 8, 32])
    p.add_argument("--ranks", type=int, nargs="+", default=[8, 16, 64])
    p.add_argument("--prompt", type=int, default=128)
    p.add_argument("--new", type=int, default=32, help="your sql and summary answers average 25 and 37 tokens")
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--steps", type=int, default=32)
    a = p.parse_args()
    dev, B = a.device, a.batch
    torch.manual_seed(0)
    ids = torch.randint(0, 1000, (B, a.prompt), device=dev)
    res = {"args": vars(a), "torch": torch.__version__, "serve": [], "step": [],
           "gpu": torch.cuda.get_device_name() if dev == "cuda" else "cpu"}
    print(f"{res['gpu']} | {B} requests, {a.prompt}-token prompts, {a.new} new tokens each")

    started = []

    def run(model, ids, max_new):
        """generate(), but reads each token back as a server must, and notes when a group gets its first one."""
        cache = KVCache(model.cfg, len(ids), ids.shape[1] + max_new, ids.device, model.embed_tokens.weight.dtype)
        nxt, out = ids, []
        for i in range(max_new):
            nxt = pick(model(nxt, cache, last_only=True))
            out.append(nxt.cpu())                       # waits for the GPU
            if i == 0:
                started.append(time.perf_counter())
        return torch.cat(out, 1).to(ids.device)

    def fill(rank, count):
        """A fresh model with `count` adapters of this rank on the GPU."""
        model = load_model(a.model, dev)
        lora = MultiLoRA(model, count, rank)
        for i in range(count):
            lora.load(i + 1, f"{a.random}/r{rank}-{i:03d}")
        return model, lora

    def step_times(model):
        """Decode steps at the full batch: total, launch and GPU-only milliseconds."""
        cache = KVCache(model.cfg, B, a.prompt + a.steps + 16, dev, model.embed_tokens.weight.dtype)
        nxt = pick(model(ids, cache, last_only=True))
        total, launch, gpu, late = [], [], [], 0
        for _ in range(a.steps):
            sync()
            t0 = time.perf_counter()
            nxt = pick(model(nxt, cache, last_only=True))
            launch.append(1000 * (time.perf_counter() - t0))
            sync()
            total.append(1000 * (time.perf_counter() - t0))
        if dev == "cuda":
            timer = GpuTimer(model)
            for _ in range(10):
                nxt, ms, bad = timer(lambda: pick(model(nxt, cache, last_only=True)))
                gpu.append(ms)
                late += bad
        return {"tpot_ms": st.median(total), "launch_ms": st.median(launch),
                "gpu_ms": st.median(gpu) if gpu else None, "late": late}

    for rank in a.ranks:
        model, lora = fill(rank, max(a.adapters))
        print(f"\n===== rank {rank}: {max(a.adapters)} adapters use {lora.bytes() / 1e6:.0f} MB on the GPU")
        print("  adapters   way      tokens/s   finish ms   everyone started ms")
        for n in a.adapters:
            slots = [i % n + 1 for i in range(B)]
            times = {w: [] for w in ("base", "swap", "group", "mixed")}
            firsts = {w: [] for w in times}
            for _ in range(a.reps):
                for way in times:
                    started.clear()
                    sync()
                    t0 = time.perf_counter()
                    serve(model, lora, ids, slots, a.new, way, run)
                    sync()
                    times[way].append(1000 * (time.perf_counter() - t0))
                    firsts[way].append(1000 * (started[-1] - t0))   # the last group's first token
            for way in times:
                ms, first = st.median(times[way]), st.median(firsts[way])
                tps = 1000 * B * a.new / ms
                res["serve"].append({"rank": rank, "adapters": n, "way": way, "tokens_per_s": tps, "ms": ms,
                                     "all_ms": times[way], "everyone_started_ms": first})
                print(f"  {n:8d}   {way:6s} {tps:10.0f} {ms:11.0f} {first:21.0f}", flush=True)

        ms = []
        for i in range(10):
            sync()
            t0 = time.perf_counter()
            lora.merge(i % max(a.adapters) + 1)
            sync()
            ms.append(1000 * (time.perf_counter() - t0))
        lora.unmerge()
        res.setdefault("merge_ms", {})[rank] = st.median(ms)
        print(f"  adding one adapter into W and restoring the last one: {st.median(ms):.1f} ms")

        print("  one decode step          TPOT ms   launch ms   GPU ms")
        for name, setup in [("base", lora.use_none), ("one adapter", lambda: lora.use_one(1)),
                            ("mixed", lambda: lora.use_rows([i % max(a.adapters) + 1 for i in range(B)]))]:
            setup()
            r = step_times(model)
            res["step"].append({"rank": rank, "way": name, **r})
            gpu = f"{r['gpu_ms']:8.2f}" if r["gpu_ms"] is not None else "     n/a"
            note = f"   (GPU time unreliable: {r['late']} late)" if r["late"] else ""
            print(f"  {name:22s} {r['tpot_ms']:9.1f} {r['launch_ms']:11.1f} {gpu}{note}", flush=True)
        del model, lora

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=2)
    print(f"\nSaved {a.out}")


if __name__ == "__main__":
    main()
