"""Qwen2 from scratch: the forward pass and the KV cache.

Shape letters used in the comments:
  B = requests in the batch      T = tokens in this pass     S = tokens so far (cached + new)
  D = 1536 (vector per token)    H = 12 query heads          K = 2 key/value heads     d = 128 (= D / H)

Module names match the names inside model.safetensors, so the real weights load directly.
"""
import json
import os
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file


@dataclass
class Config:
    vocab_size: int
    hidden_size: int            # D
    intermediate_size: int      # MLP width, 8960
    num_hidden_layers: int      # 28
    num_attention_heads: int    # H
    num_key_value_heads: int    # K
    rms_norm_eps: float
    rope_theta: float

    @property
    def head_dim(self):         # d
        return self.hidden_size // self.num_attention_heads

    @classmethod
    def from_dir(cls, model_dir):
        with open(os.path.join(model_dir, "config.json")) as f:
            raw = json.load(f)
        assert raw.get("tie_word_embeddings"), "this code expects tied input/output embeddings"
        return cls(**{name: raw[name] for name in cls.__dataclass_fields__})


# ---------------------------------------------------------------- 1. KV cache
class KVCache:
    """Room for the keys and values of every layer, reserved once up front.

    `length` is how many positions are filled. All requests in the batch have the same length.
    """
    mask = None                 # every stored position is real, so nothing needs hiding

    def __init__(self, cfg, batch, max_len, device, dtype):
        shape = (cfg.num_hidden_layers, batch, cfg.num_key_value_heads, max_len, cfg.head_dim)
        self.k = torch.zeros(shape, device=device, dtype=dtype)
        self.v = torch.zeros(shape, device=device, dtype=dtype)
        self.max_len = max_len
        self.length = 0

    def positions(self, T):
        """The position numbers of the T tokens about to run."""
        return torch.arange(self.length, self.length + T, device=self.k.device)

    def update(self, layer, k_new, v_new):
        """Store this pass's K and V, then return everything stored so far for the layer."""
        start, end = self.length, self.length + k_new.shape[2]
        assert end <= self.max_len, f"KV cache full: need {end}, have {self.max_len}"
        self.k[layer, :, :, start:end] = k_new
        self.v[layer, :, :, start:end] = v_new
        return self.k[layer, :, :, :end], self.v[layer, :, :, :end]

    def advance(self, T):
        self.length += T

    def bytes(self):
        return self.k.nbytes + self.v.nbytes


class RowCache(KVCache):
    """A KV cache where every row has its own length, so requests can join and leave at any time.

    Used for decode only: one new token per row. Length 0 means the row is empty.
    """

    def __init__(self, cfg, batch, max_len, device, dtype):
        super().__init__(cfg, batch, max_len, device, dtype)
        self.lengths = [0] * batch
        self.rows = torch.arange(batch, device=device)

    def positions(self, T):
        assert T == 1, "RowCache is for decode: one token per row"
        self.end = max(self.lengths) + 1                                    # the longest row, new token included
        assert self.end <= self.max_len, f"KV cache full: need {self.end}, have {self.max_len}"
        self.pos = torch.tensor(self.lengths, device=self.k.device)         # [B], where each new token goes
        # Row i may look at positions 0 .. its own length. Anything later is left over from an older request.
        seen = torch.arange(self.end, device=self.k.device)[None] <= self.pos[:, None]
        self.mask = seen[:, None, None, :]                                  # [B, 1, 1, S]
        return self.pos[:, None, None]                                      # [B, 1, 1]

    def update(self, layer, k_new, v_new):
        self.k[layer][self.rows, :, self.pos] = k_new[:, :, 0]
        self.v[layer][self.rows, :, self.pos] = v_new[:, :, 0]
        return self.k[layer, :, :, :self.end], self.v[layer, :, :, :self.end]

    def advance(self, T):
        self.lengths = [n + 1 if n else 0 for n in self.lengths]


# ---------------------------------------------------------------- 2. Small pieces
class RMSNorm(nn.Module):
    """Divide each token's vector by its root-mean-square size, then apply a learned scale."""

    def __init__(self, dim, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        dtype = x.dtype
        x = x.float()                       # squaring needs more precision than bf16 has
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * x.to(dtype)


def rope_angles(cfg, positions, dtype):
    """cos and sin of the rotation for each position. [T] -> [T, d], or [B, 1, 1] -> [B, 1, 1, d]."""
    d = cfg.head_dim
    pair = torch.arange(0, d, 2, device=positions.device).float() / d      # d/2 pairs of numbers
    speed = 1.0 / (cfg.rope_theta ** pair)                                 # early pairs turn fast
    angle = positions.float()[..., None] * speed                           # [..., d/2]
    angle = torch.cat([angle, angle], dim=-1)                              # [..., d]
    return angle.cos().to(dtype), angle.sin().to(dtype)


def rotate(x, cos, sin):
    """Rotate each pair (x[i], x[i + d/2]) by its angle. x is [B, heads, T, d]."""
    a, b = x.chunk(2, dim=-1)
    return x * cos + torch.cat([-b, a], dim=-1) * sin


# ---------------------------------------------------------------- 3. Attention
class Attention(nn.Module):
    fold_heads = True       # False = the first version, which copies K and V 6x (kept to compare)

    def __init__(self, cfg, layer):
        super().__init__()
        self.cfg, self.layer = cfg, layer
        D, d = cfg.hidden_size, cfg.head_dim
        H, K = cfg.num_attention_heads, cfg.num_key_value_heads
        self.q_proj = nn.Linear(D, H * d, bias=True)        # Qwen2 has biases on q, k, v only
        self.k_proj = nn.Linear(D, K * d, bias=True)
        self.v_proj = nn.Linear(D, K * d, bias=True)
        self.o_proj = nn.Linear(H * d, D, bias=False)

    def forward(self, x, cos, sin, cache=None):
        B, T, _ = x.shape
        d, H, K = self.cfg.head_dim, self.cfg.num_attention_heads, self.cfg.num_key_value_heads

        # Project, then split into heads: [B, T, heads * d] -> [B, heads, T, d]
        q = self.q_proj(x).view(B, T, H, d).transpose(1, 2)
        k = self.k_proj(x).view(B, T, K, d).transpose(1, 2)
        v = self.v_proj(x).view(B, T, K, d).transpose(1, 2)

        # Position goes into q and k only. Cached keys were already rotated when stored.
        q, k = rotate(q, cos, sin), rotate(k, cos, sin)

        if cache is not None:
            k, v = cache.update(self.layer, k, v)           # now [B, K, S, d]
        S = k.shape[2]

        # No token may see the future.
        #   T == 1 : decode. Everything stored is the past, so no causal mask is needed.
        #            With a RowCache, `mask` hides leftovers past the end of the shorter rows.
        #   T == S : prefill. Use the standard lower-triangular mask.
        assert T == 1 or T == S, "feed the whole prompt at once, then one token at a time"
        mask = cache.mask if cache is not None else None

        # Grouped-query attention: each K/V head serves H / K = 6 query heads.
        # scaled_dot_product_attention computes softmax(q @ k^T / sqrt(d)) @ v in one GPU kernel.
        if T == 1 and self.fold_heads:
            # Decode: treat the 6 query heads that share a K/V head as 6 "tokens" of that head.
            # The answer is identical and the cache is read in place, with no copy.
            out = F.scaled_dot_product_attention(q.reshape(B, K, H // K, d), k, v, attn_mask=mask)
            out = out.reshape(B, H, 1, d)
        else:
            # Prefill needs the causal mask, so repeat K and V to 12 heads: [B, H, S, d]
            k = k.repeat_interleave(H // K, dim=1)
            v = v.repeat_interleave(H // K, dim=1)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=(T > 1))
        return self.o_proj(out.transpose(1, 2).reshape(B, T, H * d))


# ---------------------------------------------------------------- 4. MLP and layer
class MLP(nn.Module):
    """SwiGLU: one projection decides how much of the other gets through."""

    def __init__(self, cfg):
        super().__init__()
        D, M = cfg.hidden_size, cfg.intermediate_size
        self.gate_proj = nn.Linear(D, M, bias=False)
        self.up_proj = nn.Linear(D, M, bias=False)
        self.down_proj = nn.Linear(M, D, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Layer(nn.Module):
    def __init__(self, cfg, layer):
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.self_attn = Attention(cfg, layer)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.mlp = MLP(cfg)

    def forward(self, x, cos, sin, cache):
        # Each part ADDS to x, so information can flow straight through all 28 layers.
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, cache)
        return x + self.mlp(self.post_attention_layernorm(x))


# ---------------------------------------------------------------- 5. Whole model
class Qwen2(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList(Layer(cfg, i) for i in range(cfg.num_hidden_layers))
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)

    def hidden(self, ids, cache=None):
        """ids [B, T] -> the vector for each token after all layers, [B, T, D]."""
        T = ids.shape[1]
        x = self.embed_tokens(ids)                                  # [B, T, D]
        positions = cache.positions(T) if cache is not None else torch.arange(T, device=ids.device)
        cos, sin = rope_angles(self.cfg, positions, x.dtype)        # same for every layer

        for layer in self.layers:
            x = layer(x, cos, sin, cache)
        if cache is not None:
            cache.advance(T)                                        # only after ALL layers stored
        return x

    def logits(self, x):
        """Vectors -> scores for the next token. The embedding table is reused as the output matrix."""
        return F.linear(self.norm(x), self.embed_tokens.weight)

    def forward(self, ids, cache=None, last_only=False):
        """ids [B, T] -> [B, T, vocab], or [B, 1, vocab] if last_only."""
        x = self.hidden(ids, cache)
        if last_only:
            x = x[:, -1:]                                           # generation needs only the last
        return self.logits(x)


def load_model(model_dir, device="cuda", dtype=torch.bfloat16):
    cfg = Config.from_dir(model_dir)
    with torch.device("meta"):                      # build the structure without using memory
        model = Qwen2(cfg)
    weights = {}
    for name in sorted(os.listdir(model_dir)):
        if name.endswith(".safetensors"):
            weights.update(load_file(os.path.join(model_dir, name)))
    weights = {k.removeprefix("model."): v.to(device, dtype)
               for k, v in weights.items() if k != "lm_head.weight"}
    model.load_state_dict(weights, strict=True, assign=True)        # strict: every name must match
    return model.eval().requires_grad_(False)
