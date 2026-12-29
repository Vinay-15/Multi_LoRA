"""Is our model correct? Compare it with Hugging Face on the same weights.

  python test_model.py                          tiny random model on the CPU (seconds)
  python test_model.py --model $MODEL_DIR       the real model on the GPU
"""
import argparse
import tempfile

import torch
from transformers import AutoModelForCausalLM, Qwen2Config

from generate import generate, generate_no_cache
from model import Attention, KVCache, load_model


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")
    if not ok:
        raise SystemExit(1)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model")
    a = p.parse_args()
    torch.manual_seed(0)

    if a.model:
        path, device = a.model, "cuda"
    else:
        path, device = tempfile.mkdtemp(), "cpu"
        cfg = Qwen2Config(vocab_size=1000, hidden_size=96, intermediate_size=256, num_hidden_layers=3,
                          num_attention_heads=12, num_key_value_heads=2, rope_theta=1e6,
                          rms_norm_eps=1e-6, tie_word_embeddings=True)
        AutoModelForCausalLM.from_config(cfg).save_pretrained(path)

    # float32, so any difference is a bug and not bf16 rounding
    hf = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float32).to(device).eval()
    ours = load_model(path, device, torch.float32)
    ids = torch.randint(0, 1000, (2, 50), device=device)

    a_, b_ = hf(ids).logits, ours(ids)
    diff = (a_ - b_).abs().max().item()
    check("logits match Hugging Face", diff < 1e-3 * a_.abs().max().item(), f"max difference {diff:.1e}")

    # 30 tokens as prefill, then 20 one at a time, must equal one full pass
    for name, fold in [("copy", False), ("fold", True)]:
        Attention.fold_heads = fold
        cache = KVCache(ours.cfg, 2, 50, device, torch.float32)
        parts = [ours(ids[:, :30], cache)] + [ours(ids[:, i:i + 1], cache) for i in range(30, 50)]
        diff = (torch.cat(parts, 1) - b_).abs().max().item()
        check(f"cached pass equals full pass ({name})", diff < 1e-3 * b_.abs().max().item(),
              f"max difference {diff:.1e}")

    ref = hf.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=20, min_new_tokens=20,
                      do_sample=False, repetition_penalty=1.0, temperature=None, top_p=None, top_k=None)[:, 50:]
    # HF bans the end token while min_new_tokens is active, so compare only if we never produced it
    mine, slow = generate(ours, ids, 20), generate_no_cache(ours, ids, 20)
    check("generation is the same with and without cache", torch.equal(mine, slow))
    eos = hf.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    if eos & set(mine.flatten().tolist()):
        print("SKIP  generation matches Hugging Face  (an end token was produced)")
    else:
        check("generation matches Hugging Face", torch.equal(mine, ref))
    print("\nAll checks passed.")


if __name__ == "__main__":
    main()
