"""Greedy generation, with and without the KV cache.

  python generate.py --model $MODEL_DIR --prompt "Explain what a GPU does in two sentences."
"""
import argparse
import time

import torch

from model import KVCache, load_model


@torch.inference_mode()
def generate_no_cache(model, ids, max_new, stop=()):
    """Every step runs the WHOLE sequence again."""
    start = ids.shape[1]
    for _ in range(max_new):
        logits = model(ids, last_only=True)
        nxt = logits[:, -1].argmax(-1, keepdim=True)        # greedy: take the top score
        ids = torch.cat([ids, nxt], dim=1)
        if stop and nxt[0, 0].item() in stop:
            break
    return ids[:, start:]


@torch.inference_mode()
def generate(model, ids, max_new, stop=()):
    """Prefill the prompt once, then feed one token at a time.

    With several requests, it runs until every row has produced a stop token. Rows that finish
    early keep going, so cut each row at its first stop token.
    """
    B, T = ids.shape
    w = model.embed_tokens.weight
    cache = KVCache(model.cfg, B, T + max_new, w.device, w.dtype)

    stop_ids = torch.tensor(sorted(stop), device=ids.device)
    done = torch.zeros(B, dtype=torch.bool, device=ids.device)

    nxt = model(ids, cache, last_only=True)[:, -1].argmax(-1, keepdim=True)         # prefill
    out = [nxt]
    while len(out) < max_new:
        if stop:
            done |= torch.isin(nxt[:, 0], stop_ids)
            if done.all():
                break
        nxt = model(nxt, cache, last_only=True)[:, -1].argmax(-1, keepdim=True)     # decode
        out.append(nxt)
    return torch.cat(out, dim=1)


if __name__ == "__main__":
    from transformers import AutoTokenizer

    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--prompt", default="Explain what a GPU does in two sentences.")
    p.add_argument("--max-new", type=int, default=128)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()

    tok = AutoTokenizer.from_pretrained(a.model)
    model = load_model(a.model, a.device)
    chat = tok.apply_chat_template([{"role": "user", "content": a.prompt}],
                                   tokenize=False, add_generation_prompt=True)
    ids = torch.tensor([tok(chat)["input_ids"]], device=a.device)
    stop = {tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")}

    generate(model, ids, 4)                                 # warm-up, not timed
    for name, fn in [("with KV cache", generate), ("no KV cache", generate_no_cache)]:
        t0 = time.perf_counter()
        out = fn(model, ids, a.max_new, stop)[0].tolist()   # .tolist() waits for the GPU
        dt = time.perf_counter() - t0
        print(f"\n--- {name}: {len(out)} tokens in {dt:.2f} s ({1000 * dt / len(out):.1f} ms per token)")
        print(tok.decode(out, skip_special_tokens=True))
