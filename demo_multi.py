"""One batch, four users, four different adapters.

The same prompt goes in four times. Row 0 uses the base model and rows 1 to 3 use your trained adapters,
all in the same forward pass. (Prompts of different lengths in one batch come in Phase 4.)
"""
import argparse
import time

import torch
from transformers import AutoTokenizer

from generate import generate
from model import load_model
from multi import MultiLoRA
from train import prompt_ids, read_jsonl

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--row", type=int, default=0, help="which held-out example to show")
p.add_argument("--device", default="cuda")
a = p.parse_args()

NAMES = ["base", "intent", "sql", "summary"]
tok = AutoTokenizer.from_pretrained(a.model)
stop = {tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")}
model = load_model(a.model, a.device)
lora = MultiLoRA(model, slots=3, max_rank=16)
for slot, name in enumerate(NAMES[1:], 1):
    lora.load(slot, f"adapters/{name}")


def answers(prompt, slots):
    """Returns the texts and the seconds it took."""
    ids = torch.tensor([prompt_ids(tok, prompt)] * len(slots), device=a.device)
    t0 = time.perf_counter()
    lora.use_rows(slots)
    gen = generate(model, ids, 96, stop).tolist()               # .tolist() waits for the GPU
    dt = time.perf_counter() - t0
    cut = [seq[:next((k for k, t in enumerate(seq) if t in stop), len(seq))] for seq in gen]
    return [tok.decode(seq).strip() for seq in cut], dt


with torch.inference_mode():
    answers("Hello", [0, 1, 2, 3])                              # warm-up
    for task in NAMES[1:]:
        row = read_jsonl(f"data/{task}/eval.jsonl")[a.row]
        together, t_mixed = answers(row["prompt"], [0, 1, 2, 3])
        alone = [answers(row["prompt"], [s]) for s in range(4)]
        print(f"\n===== a {task} prompt, ending in: ...{row['prompt'][-110:]!r}")
        print(f"expected   {row['answer']}")
        for name, text in zip(NAMES, together):
            print(f"{name:8s}   {text!r}")
        same = sum(x == texts[0] for x, (texts, _) in zip(together, alone))
        print(f"together {1000 * t_mixed:.0f} ms, one after another {1000 * sum(t for _, t in alone):.0f} ms; "
              f"{same} of 4 answers are word-for-word the same both ways")
