"""Watch the engine work, step by step.

Six users share an engine with only 3 rows, so somebody has to wait. Every time something changes, this prints
who joined, which row and adapter slot they got, who finished, and who is still waiting.

  python watch_engine.py --model $MODEL_DIR               continuous batching
  python watch_engine.py --model $MODEL_DIR --static      static batching, to compare
"""
import argparse
import time

from transformers import AutoTokenizer

from engine import Engine, Request
from model import load_model
from multi import MultiLoRA
from train import prompt_ids, read_jsonl

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--static", action="store_true")
p.add_argument("--rows", type=int, default=3)
p.add_argument("--device", default="cuda")
a = p.parse_args()

SLOTS = {"base": 0, "intent": 1, "sql": 2, "summary": 3}
# name, adapter, which held-out example, most new tokens, the step before which the user arrives
USERS = [("A", "summary", 0, 60, 0), ("B", "sql", 0, 60, 0), ("C", "intent", 0, 60, 0),
         ("D", "sql", 1, 60, 0), ("E", "intent", 1, 60, 6), ("F", "base", 1, 20, 6)]


class Watched(Engine):
    """The same engine. It only writes down who joins and who leaves."""
    notes = []

    def join(self, events):
        before = list(self.rows)
        joined = super().join(events)
        for row, req in enumerate(self.rows):
            if req and req is not before[row]:
                self.notes.append(f"{req.name} joins row {row}: adapter {req.adapter} (slot {req.slot}), "
                                  f"prompt of {len(req.ids)} tokens")
        return joined

    def leave(self, row):
        req = self.rows[row]
        self.notes.append(f"{req.name} is finished: {len(req.out)} tokens, so row {row} is free")
        super().leave(row)


tok = AutoTokenizer.from_pretrained(a.model)
model = load_model(a.model, a.device)
lora = MultiLoRA(model, slots=3, max_rank=16)
for name, slot in SLOTS.items():
    if slot:
        lora.load(slot, f"adapters/{name}")
stop = {tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")}
engine = Watched(model, lora, rows=a.rows, stop=stop, static=a.static)

warm = Request([1] * 50, 1, 4)                      # the first GPU calls are always slow, so do some first
warm.name, warm.adapter = "warm-up", "intent"
engine.submit(warm)
while engine.busy():
    engine.step()
engine.notes.clear()

users, coming = [], []
for name, adapter, i, max_new, arrives in USERS:
    data = read_jsonl(f"data/{'summary' if adapter == 'base' else adapter}/eval.jsonl")
    req = Request(prompt_ids(tok, data[i]["prompt"]), SLOTS[adapter], max_new)
    req.name, req.adapter, req.arrives, req.times = name, adapter, arrives, []
    users.append(req)
    coming.append(req)

print(f"\n{'static' if a.static else 'continuous'} batching, {a.rows} rows")
step = quiet = 0
while coming or engine.busy():
    for req in [r for r in coming if r.arrives == step]:
        req.start = time.perf_counter()
        engine.submit(req)
        engine.notes.append(f"{req.name} arrives and wants {req.adapter}")
        coming.remove(req)
    events = engine.step()                          # <- all the real work happens here
    now = time.perf_counter()
    for req, token, finished in events:
        if token is not None:
            req.times.append(now)
        if finished:
            req.end = now
    if engine.notes:
        if quiet:
            print(f"\n   ... {quiet} steps where every running user just gets one more token")
        print(f"\nstep {step}")
        for note in engine.notes:
            print(f"   {note}")
        rows = "   ".join(f"row {i}: {r.name + ' ' + r.adapter if r else 'empty'}" for i, r in enumerate(engine.rows))
        print(f"   after this step  | {rows} | waiting: {' '.join(r.name for r in engine.waiting) or 'nobody'}")
        engine.notes.clear()
        quiet = 0
    else:
        quiet += 1
    step += 1

print("\nWhat each user felt (ms)")
print("  user  adapter    TTFT    TPOT    total   tokens   answer")
for r in users:
    ttft = 1000 * (r.times[0] - r.start) if r.times else float("nan")
    tpot = 1000 * (r.times[-1] - r.times[0]) / (len(r.times) - 1) if len(r.times) > 1 else float("nan")
    print(f"  {r.name:4s}  {r.adapter:8s} {ttft:6.0f}  {tpot:6.1f}  {1000 * (r.end - r.start):7.0f}   {len(r.out):6d}   "
          f"{tok.decode(r.out)[:50]!r}")
