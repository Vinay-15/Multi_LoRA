"""Train one LoRA adapter.

  python train.py --model $MODEL_DIR --task sql        ->  adapters/sql/
"""
import argparse
import json
import os
import random
import time

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from lora import add_lora, save_adapter
from model import load_model


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def prompt_ids(tok, prompt):
    """The prompt in Qwen's chat format, exactly as it looks when serving."""
    text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
    return tok(text)["input_ids"]


def encode(tok, row):
    p = prompt_ids(tok, row["prompt"])
    a = tok(row["answer"])["input_ids"] + [tok.convert_tokens_to_ids("<|im_end|>")]     # learn when to stop
    return p + a, len(p)


def make_batch(items, device):
    """Pad on the right. Returns ids, plus the positions whose NEXT token is part of an answer."""
    T = max(len(ids) for ids, _ in items)
    ids = torch.zeros(len(items), T, dtype=torch.long)
    target = torch.full((len(items), T), -1)
    for i, (seq, n_prompt) in enumerate(items):
        ids[i, :len(seq)] = torch.tensor(seq)
        # position t predicts token t + 1, so the first useful position is the last prompt token
        target[i, n_prompt - 1:len(seq) - 1] = torch.tensor(seq[n_prompt:])
    return ids.to(device), target.to(device)


def loss_fn(model, ids, target):
    x = model.hidden(ids)                           # [B, T, D]
    keep = target >= 0                              # answers only: no loss on the prompt or padding
    logits = model.logits(x[keep])                  # score only those positions, which saves a lot of memory
    return F.cross_entropy(logits.float(), target[keep])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--task", required=True, choices=["intent", "sql", "summary"])
    p.add_argument("--data", default="data")
    p.add_argument("--out", default="adapters")
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--alpha", type=int, default=32)
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--max-len", type=int, default=768)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)

    tok = AutoTokenizer.from_pretrained(a.model)
    rows = read_jsonl(f"{a.data}/{a.task}/train.jsonl")[:a.steps * a.batch * 2]
    items = [encode(tok, r) for r in rows]
    kept = [x for x in items if len(x[0]) <= a.max_len]
    print(f"{a.task}: {len(kept)} examples ({len(items) - len(kept)} dropped for length), "
          f"average {sum(len(x[0]) for x in kept) / len(kept):.0f} tokens")

    model = load_model(a.model, a.device)
    params = add_lora(model, a.rank, a.alpha)
    n_train, n_all = sum(x.numel() for x in params), sum(x.numel() for x in model.parameters())
    print(f"training {n_train / 1e6:.2f}M of {n_all / 1e6:.0f}M numbers ({100 * n_train / n_all:.2f}%)")

    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    warm = max(1, a.steps // 20)                    # ramp up for 5% of the steps, then fall to zero
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warm, (a.steps - s) / max(1, a.steps - warm)))

    out = f"{a.out}/{a.task}"
    os.makedirs(out, exist_ok=True)
    order, recent, log = [], [], open(f"{out}/train_log.jsonl", "w")
    t0 = time.perf_counter()
    for step in range(1, a.steps + 1):
        if len(order) < a.batch:                    # a fresh shuffle each time the data runs out
            order = rng.sample(range(len(kept)), len(kept))
        ids, target = make_batch([kept[order.pop()] for _ in range(a.batch)], a.device)

        loss = loss_fn(model, ids, target)          # 1. how wrong are we?
        loss.backward()                             # 2. which way should each number in A and B move?
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()                                  # 3. move them a little
        sched.step()
        opt.zero_grad()

        recent.append(loss.item())
        if step % 25 == 0 or step == a.steps:
            avg = sum(recent) / len(recent)
            log.write(json.dumps({"step": step, "loss": avg}) + "\n")
            print(f"step {step:4d}  loss {avg:.3f}  {(time.perf_counter() - t0) / step:.2f} s/step", flush=True)
            recent = []
    log.close()

    size = save_adapter(model, out)
    print(f"saved {out} ({size / 1e6:.1f} MB) in {(time.perf_counter() - t0) / 60:.1f} min")
    if a.device == "cuda":
        print(f"peak GPU memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")


if __name__ == "__main__":
    main()
