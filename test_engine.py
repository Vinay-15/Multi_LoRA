"""Does a request get the same answer in a busy engine as it gets alone?

  python test_engine.py                          tiny random model on the CPU
  python test_engine.py --model $MODEL_DIR       the real model with your three trained adapters
"""
import argparse
import random

import torch

from engine import Engine, Request
from generate import generate
from model import load_model
from multi import MultiLoRA
from test_model import check
from test_multi import make_tiny


def drive(engine, reqs, arrive):
    """Request i arrives before step arrive[i]. Returns the step at which each one started and finished."""
    start, end, step = {}, {}, 0
    while len(end) < len(reqs):
        for i, req in enumerate(reqs):
            if arrive[i] == step:
                engine.submit(req)
        for req, _, finished in engine.step():
            i = reqs.index(req)
            start.setdefault(i, step)
            if finished:
                end[i] = step
        step += 1
        assert step < 2000, "the engine is stuck"
    return start, end


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model")
    p.add_argument("--adapters", nargs="+", default=["adapters/intent", "adapters/sql", "adapters/summary"])
    a = p.parse_args()
    torch.manual_seed(0)
    rng = random.Random(0)
    path, folders = (a.model, a.adapters) if a.model else make_tiny()
    device = "cuda" if a.model else "cpu"
    model = load_model(path, device, torch.float32)             # float32, so a difference is a bug
    lora = MultiLoRA(model, slots=3, max_rank=16)
    for s, folder in enumerate(folders, 1):
        lora.load(s, folder)

    # 20 requests with different lengths, adapters and arrival times, but only 4 rows
    jobs = [([rng.randrange(1000) for _ in range(rng.choice([1, 5, 17, 40, 90]))], rng.randrange(4),
             rng.randint(1, 25)) for _ in range(20)]
    arrive = sorted(rng.randrange(40) for _ in jobs)
    alone = []
    for ids, slot, max_new in jobs:
        lora.use_rows([slot])
        alone.append(generate(model, torch.tensor([ids], device=device), max_new)[0].tolist())

    for static in (False, True):
        name = "static" if static else "continuous"
        engine = Engine(model, lora, rows=4, max_len=128, static=static, prefill_tokens=100)
        reqs = [Request(*job) for job in jobs]
        drive(engine, reqs, arrive)
        same = sum(req.out == ref for req, ref in zip(reqs, alone))
        check(f"{name}: every answer matches the request running alone", same == len(jobs), f"{same} of {len(jobs)}")
        check(f"{name}: all rows are free at the end", not engine.busy() and engine.cache.lengths == [0] * 4)

    # Who gets in when: two rows, a long request, a short one, and a third that has to wait
    for static in (False, True):
        engine = Engine(model, lora, rows=2, max_len=128, static=static)
        reqs = [Request([1, 2, 3], 0, 30), Request([4, 5], 1, 3), Request([6, 7, 8, 9], 2, 3)]
        start, end = drive(engine, reqs, [0, 0, 0])
        if static:
            check("static: the third waits for the whole batch", start[2] > end[0])
        else:
            check("continuous: the third starts as soon as a row is free", start[2] == end[1] + 1 < end[0])

    # Stop tokens and cancelling
    ids, slot, _ = max(zip(jobs, alone), key=lambda x: len(set(x[1])))[0]
    lora.use_rows([slot])
    ref = generate(model, torch.tensor([ids], device=device), 20)[0].tolist()
    engine = Engine(model, lora, rows=2, max_len=128, stop={ref[-1]})
    req = Request(ids, slot, 20)
    drive(engine, [req], [0])
    check("a stop token ends the answer and is not part of it", req.out == ref[:ref.index(ref[-1])])
    engine = Engine(model, lora, rows=1, max_len=128)
    gone, quits, stays = Request(ids, 0, 30), Request(ids, 0, 30), Request(ids, slot, 20)
    engine.submit(gone), engine.submit(quits), engine.submit(stays)
    engine.step()
    gone.cancelled = quits.cancelled = True                     # one is running, the other still waiting
    while engine.busy():
        engine.step()
    check("a cancelled request frees its row for the next one", stays.out == ref and len(gone.out) < 5 and not quits.out)
    try:
        engine.submit(Request([1] * 120, 0, 20))
        check("too-long requests are refused", False)
    except ValueError:
        check("too-long requests are refused", True)
    print("\nAll checks passed.")


if __name__ == "__main__":
    main()
