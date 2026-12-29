"""Score the base model and an adapter on held-out examples.

  python evaluate.py --model $MODEL_DIR --task sql     ->  results/eval_sql.json
"""
import argparse
import json
import os
import re
from collections import defaultdict

import torch
from transformers import AutoTokenizer

from generate import generate
from lora import load_adapter
from model import load_model
from train import prompt_ids, read_jsonl

MAX_NEW = {"intent": 24, "sql": 128, "summary": 128}
SCORE_NAME = {"intent": "accuracy", "sql": "exact match", "summary": "ROUGE-L"}


def words(s):
    return re.findall(r"[a-z0-9]+", s.lower())


def clean_sql(s):
    """Ignore differences that don't change the query's meaning here: code fences, spacing, quotes, case."""
    s = re.sub(r"```(?:sql)?", " ", s)
    s = s.replace('"', "'").strip().rstrip(";").lower()
    return re.sub(r"\s+", "", s)


def rouge_l(pred, ref):
    """Longest run of words shared in order (gaps allowed), as an F1 score from 0 to 1."""
    p, r = words(pred), words(ref)
    row = [0] * (len(r) + 1)
    for x in p:
        prev = 0
        for j, y in enumerate(r, 1):
            prev, row[j] = row[j], (prev + 1 if x == y else max(row[j], row[j - 1]))
    lcs = row[-1]
    return 2 * lcs / (len(p) + len(r)) if lcs else 0.0


def score(task, pred, ref):
    if task == "intent":
        return float(words(pred) == words(ref))
    if task == "sql":
        return float(clean_sql(pred) == clean_sql(ref))
    return rouge_l(pred, ref)


def answer_all(model, tok, rows, max_new, device, batch=16):
    """Greedy answers. Prompts of equal length run together, so no padding is needed yet."""
    stop = {tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")}
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        ids = prompt_ids(tok, r["prompt"])
        groups[len(ids)].append((i, ids))
    out = [None] * len(rows)
    for group in groups.values():
        for s in range(0, len(group), batch):
            part = group[s:s + batch]
            gen = generate(model, torch.tensor([ids for _, ids in part], device=device), max_new, stop).tolist()
            for (i, _), seq in zip(part, gen):
                end = next((k for k, t in enumerate(seq) if t in stop), len(seq))
                out[i] = (tok.decode(seq[:end]).strip(), end)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--task", required=True, choices=list(MAX_NEW))
    p.add_argument("--adapter", help="default: adapters/<task>")
    p.add_argument("--data", default="data")
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()

    tok = AutoTokenizer.from_pretrained(a.model)
    rows = read_jsonl(f"{a.data}/{a.task}/eval.jsonl")[:a.n]
    model = load_model(a.model, a.device)
    res = {"task": a.task, "metric": SCORE_NAME[a.task], "n": len(rows)}
    answers = {}
    for name in ("base", "adapter"):
        if name == "adapter":
            load_adapter(model, a.adapter or f"adapters/{a.task}")
        answers[name] = answer_all(model, tok, rows, MAX_NEW[a.task], a.device)
        s = [score(a.task, pred, r["answer"]) for (pred, _), r in zip(answers[name], rows)]
        length = sum(n for _, n in answers[name]) / len(rows)
        res[name] = {"score": sum(s) / len(s), "avg_output_tokens": length}
        print(f"{a.task:8s} {name:8s} {SCORE_NAME[a.task]} {100 * sum(s) / len(s):5.1f}%   "
              f"average output {length:.0f} tokens", flush=True)

    print("\nTwo examples:")
    for i in range(min(2, len(rows))):
        print(f"  expected: {rows[i]['answer']}\n  base:     {answers['base'][i][0]}\n"
              f"  adapter:  {answers['adapter'][i][0]}\n")
    res["examples"] = [{"prompt": r["prompt"], "expected": r["answer"], "base": b[0], "adapter": c[0]}
                       for r, b, c in zip(rows, answers["base"], answers["adapter"])]
    os.makedirs("results", exist_ok=True)
    with open(f"results/eval_{a.task}.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
