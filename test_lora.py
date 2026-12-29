"""Is our LoRA correct?

  python test_lora.py                           tiny random model on the CPU
  python test_lora.py --model $MODEL_DIR        the real model on the GPU
"""
import argparse
import tempfile

import torch
from transformers import AutoModelForCausalLM, Qwen2Config

from lora import add_lora, load_adapter, lora_layers, save_adapter
from model import load_model
from test_model import check
from train import loss_fn, make_batch


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model")
    a = p.parse_args()
    torch.manual_seed(0)
    if a.model:
        path, device = a.model, "cuda"
    else:
        path, device = tempfile.mkdtemp(), "cpu"
        AutoModelForCausalLM.from_config(Qwen2Config(
            vocab_size=1000, hidden_size=96, intermediate_size=256, num_hidden_layers=3, num_attention_heads=12,
            num_key_value_heads=2, rope_theta=1e6, rms_norm_eps=1e-6, tie_word_embeddings=True)).save_pretrained(path)

    model = load_model(path, device, torch.float32)
    ids = torch.randint(0, 1000, (2, 40), device=device)
    close = lambda x, y: (x - y).abs().max().item() < 1e-3 * y.abs().max().item()

    with torch.no_grad():
        base = model(ids)
    params = add_lora(model)
    with torch.no_grad():
        check("a new adapter changes nothing (B = 0)", torch.equal(model(ids), base))

    # Overfit four fake examples: the loss must drop and the base weights must not move
    frozen = [(p, p.clone()) for p in model.parameters() if not p.requires_grad]
    ids4 = torch.randint(0, 1000, (4, 30)).tolist()
    batch = make_batch([(s, 20) for s in ids4], device)
    check("loss covers the answer tokens only", batch[1].ge(0).sum().item() == 4 * 10
          and batch[1][0, 19].item() == ids4[0][20])
    opt = torch.optim.AdamW(params, lr=1e-2 if not a.model else 1e-3)
    losses = []
    for _ in range(30):
        loss = loss_fn(model, *batch)
        loss.backward()
        opt.step()
        opt.zero_grad()
        losses.append(loss.item())
    check("training lowers the loss", losses[-1] < 0.9 * losses[0], f"{losses[0]:.2f} -> {losses[-1]:.2f}")
    check("base weights did not move", all(torch.equal(p, q) for p, q in frozen))
    del frozen, opt

    with torch.no_grad():
        ours = model(ids)
        check("the trained adapter changes the output", not close(ours, base))
        folder = tempfile.mkdtemp()
        save_adapter(model, folder, torch.float32)

        # The same thing two other ways: Hugging Face with W + scale * B A, and the PEFT library
        layers = {n.removeprefix("base_model.model."): m for n, m in lora_layers(model)}
        deltas = {n: m.scale * (m.B @ m.A) for n, m in layers.items()}
        del model, params, layers
        hf = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float32).to(device).eval()
        for n, d in deltas.items():
            hf.get_submodule(n).weight += d
        check("matches Hugging Face with the adapter merged into W", close(ours, hf(ids).logits))
        del hf
        again = load_adapter(load_model(path, device, torch.float32), folder)
        check("save and load give the same output", close(again(ids), ours))
        del again
        try:
            from peft import PeftModel
        except ImportError:
            print("SKIP  matches PEFT  (peft is not in this image)")
        else:
            hf = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float32).to(device)
            check("matches PEFT", close(ours, PeftModel.from_pretrained(hf, folder).eval()(ids).logits))
    print("\nAll checks passed.")


if __name__ == "__main__":
    main()
