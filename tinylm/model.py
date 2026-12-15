
from __future__ import annotations

import math
from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    vocab_size: int = 8192
    d_model: int = 512
    n_layers: int = 8
    n_heads: int = 8
    n_kv_heads: int | None = None
    d_ff: int = 1408
    max_seq_len: int = 512
    rope_base: float = 10000.0
    norm_eps: float = 1e-5

    @property
    def kv_heads(self) -> int:
        return self.n_kv_heads or self.n_heads

    def to_dict(self) -> dict:
        return asdict(self)


def _up(x: torch.Tensor) -> torch.Tensor:
    return x if x.dtype == torch.float64 else x.float()


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = _up(x)
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (xf * self.weight.to(xf.dtype)).to(x.dtype)


def rope_tables(head_dim: int, max_len: int, base: float, device=None):
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    t = torch.arange(max_len, device=device).float()
    freqs = torch.outer(t, inv_freq)
    return freqs.cos(), freqs.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    xf = _up(x)
    x1, x2 = xf[..., :half], xf[..., half:]
    cos = cos[None, None]
    sin = sin[None, None]
    return torch.cat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).to(x.dtype)


def plain_attention(q, k, v, causal_offset: int | None):
    if k.shape[1] != q.shape[1]:
        rep_n = q.shape[1] // k.shape[1]
        k = k.repeat_interleave(rep_n, dim=1)
        v = v.repeat_interleave(rep_n, dim=1)
    scale = 1.0 / math.sqrt(q.shape[-1])
    scores = (_up(q) @ _up(k).transpose(-2, -1)) * scale
    if causal_offset is not None:
        tq, tk = q.shape[-2], k.shape[-2]
        qpos = torch.arange(tq, device=q.device)[:, None] + causal_offset
        kpos = torch.arange(tk, device=q.device)[None, :]
        scores = scores.masked_fill(kpos > qpos, float("-inf"))
    probs = scores.softmax(dim=-1)
    return (probs @ _up(v)).to(q.dtype)


class KVCache:

    def __init__(self, cfg: ModelConfig, batch: int, device, dtype, max_len: int | None = None):
        self.max_len = max_len or cfg.max_seq_len
        hd = cfg.d_model // cfg.n_heads
        shape = (batch, cfg.kv_heads, self.max_len, hd)
        self.k = [torch.zeros(shape, device=device, dtype=dtype) for _ in range(cfg.n_layers)]
        self.v = [torch.zeros(shape, device=device, dtype=dtype) for _ in range(cfg.n_layers)]
        self.pos = 0

    def update(self, layer: int, k: torch.Tensor, v: torch.Tensor):
        t = k.shape[2]
        if self.pos + t > self.max_len:
            raise ValueError("KV cache is full")
        self.k[layer][:, :, self.pos:self.pos + t] = k
        self.v[layer][:, :, self.pos:self.pos + t] = v
        end = self.pos + t
        return self.k[layer][:, :, :end], self.v[layer][:, :, :end]


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.kv_heads
        assert cfg.n_heads % self.n_kv_heads == 0
        self.head_dim = cfg.d_model // cfg.n_heads
        d = cfg.d_model
        self.kv_dim = self.n_kv_heads * self.head_dim
        self.wqkv = nn.Parameter(torch.empty(d + 2 * self.kv_dim, d))
        self.wo = nn.Parameter(torch.empty(d, d))

    def forward(self, x, cos, sin, layer: int, cache: KVCache | None, impl: str):
        B, T, C = x.shape
        qkv = F.linear(x, self.wqkv)
        q, k, v = qkv.split([C, self.kv_dim, self.kv_dim], dim=-1)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        offset = cache.pos if cache is not None else 0
        q = apply_rope(q, cos[offset:offset + T], sin[offset:offset + T])
        k = apply_rope(k, cos[offset:offset + T], sin[offset:offset + T])

        if cache is not None:
            k, v = cache.update(layer, k, v)

        if impl == "sdpa":
            gqa = self.n_kv_heads != self.n_heads
            if offset == 0:
                y = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=gqa)
            elif T == 1:
                y = F.scaled_dot_product_attention(q, k, v, enable_gqa=gqa)
            else:
                tk = k.shape[2]
                mask = (torch.arange(tk, device=x.device)[None, :]
                        <= torch.arange(T, device=x.device)[:, None] + offset)
                y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=gqa)
        elif impl == "triton":
            from .triton_attn import flash_attention
            y = flash_attention(q, k, v, causal_offset=offset)
        else:
            y = plain_attention(q, k, v, causal_offset=offset)

        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return F.linear(y, self.wo)


class SwiGLU(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.w_gate_up = nn.Parameter(torch.empty(2 * cfg.d_ff, cfg.d_model))
        self.w_down = nn.Parameter(torch.empty(cfg.d_model, cfg.d_ff))

    def forward(self, x):
        gate, up = F.linear(x, self.w_gate_up).chunk(2, dim=-1)
        return F.linear(F.silu(gate) * up, self.w_down)


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.attn = Attention(cfg)
        self.norm2 = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.mlp = SwiGLU(cfg)

    def forward(self, x, cos, sin, layer, cache, impl):
        x = x + self.attn(self.norm1(x), cos, sin, layer, cache, impl)
        x = x + self.mlp(self.norm2(x))
        return x


class TinyLM(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Parameter(torch.empty(cfg.vocab_size, cfg.d_model))
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])
        self.norm_f = RMSNorm(cfg.d_model, cfg.norm_eps)
        cos, sin = rope_tables(cfg.d_model // cfg.n_heads, cfg.max_seq_len, cfg.rope_base)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.attn_impl = "sdpa"
        self.reset_parameters()

    def reset_parameters(self):
        std = 0.02
        out_std = std / math.sqrt(2 * self.cfg.n_layers)
        nn.init.normal_(self.tok_emb, std=std)
        for b in self.blocks:
            nn.init.normal_(b.attn.wqkv, std=std)
            nn.init.normal_(b.attn.wo, std=out_std)
            nn.init.normal_(b.mlp.w_gate_up, std=std)
            nn.init.normal_(b.mlp.w_down, std=out_std)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None,
                cache: KVCache | None = None, all_logits: bool = False):
        B, T = idx.shape
        offset = cache.pos if cache is not None else 0
        if offset + T > self.cfg.max_seq_len:
            raise ValueError("sequence longer than max_seq_len")
        x = F.embedding(idx, self.tok_emb)
        for i, block in enumerate(self.blocks):
            x = block(x, self.rope_cos, self.rope_sin, i, cache, self.attn_impl)
        if cache is not None:
            cache.pos += T
        x = self.norm_f(x)
        if targets is None:
            return F.linear(x if all_logits else x[:, -1:], self.tok_emb), None
        logits = F.linear(x, self.tok_emb)
        loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), targets.reshape(-1),
                               ignore_index=-1)
        return logits, loss

    def forward_all_logits(self, idx: torch.Tensor) -> torch.Tensor:
        x = F.embedding(idx, self.tok_emb)
        for i, block in enumerate(self.blocks):
            x = block(x, self.rope_cos, self.rope_sin, i, None, self.attn_impl)
        return F.linear(self.norm_f(x), self.tok_emb)


def filtered_probs(logits: torch.Tensor, temperature: float = 1.0, top_k: int | None = None,
                   top_p: float | None = None) -> torch.Tensor:
    logits = logits.float() / temperature
    if top_k is not None and top_k > 0:
        k = min(top_k, logits.size(-1))
        kth = torch.topk(logits, k, dim=-1).values[:, -1:]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    if top_p is not None and 0 < top_p < 1:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
        probs = sorted_logits.softmax(dim=-1)
        cum = probs.cumsum(dim=-1)
        drop = (cum - probs) > top_p
        sorted_logits = sorted_logits.masked_fill(drop, float("-inf"))
        logits = torch.full_like(logits, float("-inf")).scatter(-1, sorted_idx, sorted_logits)
    return logits.softmax(dim=-1)


def sample_next(logits: torch.Tensor, temperature: float = 1.0, top_k: int | None = None,
                top_p: float | None = None, generator: torch.Generator | None = None) -> torch.Tensor:
    if temperature <= 0:
        return logits.argmax(dim=-1, keepdim=True)
    probs = filtered_probs(logits, temperature, top_k, top_p)
    return torch.multinomial(probs, 1, generator=generator)


@torch.no_grad()
def generate(model: TinyLM, prompt_ids: list[int], max_new_tokens: int,
             temperature: float = 0.8, top_k: int | None = 50, top_p: float | None = 0.95,
             eos_id: int | None = None, use_cache: bool = True,
             generator: torch.Generator | None = None) -> list[int]:
    device = model.tok_emb.device
    dtype = model.tok_emb.dtype
    ids = list(prompt_ids)
    max_total = model.cfg.max_seq_len
    max_new_tokens = min(max_new_tokens, max_total - len(ids))
    if use_cache:
        cache = KVCache(model.cfg, 1, device, dtype)
        logits, _ = model(torch.tensor([ids], device=device), cache=cache)
        for _ in range(max_new_tokens):
            nxt = sample_next(logits[:, -1], temperature, top_k, top_p, generator)
            t = int(nxt.item())
            ids.append(t)
            if eos_id is not None and t == eos_id:
                break
            if cache.pos >= max_total:
                break
            logits, _ = model(nxt, cache=cache)
    else:
        for _ in range(max_new_tokens):
            x = torch.tensor([ids], device=device)
            logits, _ = model(x)
            nxt = sample_next(logits[:, -1], temperature, top_k, top_p, generator)
            t = int(nxt.item())
            ids.append(t)
            if eos_id is not None and t == eos_id:
                break
    return ids[len(prompt_ids):]
