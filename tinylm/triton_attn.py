
from __future__ import annotations

import math

import torch

try:
    import triton
    import triton.language as tl
    HAVE_TRITON = True
except Exception:
    HAVE_TRITON = False


if HAVE_TRITON:
    @triton.jit
    def _flash_fwd(Q, K, V, O,
                   sqb, sqh, sqt, skb, skh, skt, svb, svh, svt, sob, soh, sot,
                   H, GROUP, Tq, Tk, offset, scale,
                   BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, D: tl.constexpr,
                   CAUSAL: tl.constexpr):
        pid_m = tl.program_id(0)
        bh = tl.program_id(1)
        b = bh // H
        h = bh % H
        kvh = h // GROUP

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, D)
        q_mask = offs_m[:, None] < Tq
        q = tl.load(Q + b * sqb + h * sqh + offs_m[:, None] * sqt + offs_d[None, :],
                    mask=q_mask, other=0.0)
        qpos = offs_m + offset

        m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
        l_i = tl.zeros([BLOCK_M], tl.float32)
        acc = tl.zeros([BLOCK_M, D], tl.float32)

        hi = Tk
        if CAUSAL:
            hi = tl.minimum(Tk, offset + (pid_m + 1) * BLOCK_M)
        for start in range(0, hi, BLOCK_N):
            offs_n = start + tl.arange(0, BLOCK_N)
            kv_mask = offs_n[:, None] < Tk
            k = tl.load(K + b * skb + kvh * skh + offs_n[:, None] * skt + offs_d[None, :],
                        mask=kv_mask, other=0.0)
            s = tl.dot(q, tl.trans(k)).to(tl.float32) * scale
            valid = offs_n[None, :] < Tk
            if CAUSAL:
                valid = valid & (offs_n[None, :] <= qpos[:, None])
            s = tl.where(valid, s, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s, 1))
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(s - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, 1)
            v = tl.load(V + b * svb + kvh * svh + offs_n[:, None] * svt + offs_d[None, :],
                        mask=kv_mask, other=0.0)
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v).to(tl.float32)
            m_i = m_new

        acc = acc / l_i[:, None]
        tl.store(O + b * sob + h * soh + offs_m[:, None] * sot + offs_d[None, :],
                 acc.to(O.dtype.element_ty), mask=q_mask)


def flash_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                    causal_offset: int | None = 0, block_m: int = 64,
                    block_n: int = 64) -> torch.Tensor:
    if not HAVE_TRITON:
        raise RuntimeError("triton is not available")
    B, H, Tq, D = q.shape
    Hkv, Tk = k.shape[1], k.shape[2]
    assert H % Hkv == 0 and D in (16, 32, 64, 128)
    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    o = torch.empty_like(q)
    if Tq <= 16:
        block_m = 16
    grid = (triton.cdiv(Tq, block_m), B * H)
    _flash_fwd[grid](q, k, v, o,
                     q.stride(0), q.stride(1), q.stride(2),
                     k.stride(0), k.stride(1), k.stride(2),
                     v.stride(0), v.stride(1), v.stride(2),
                     o.stride(0), o.stride(1), o.stride(2),
                     H, H // Hkv, Tq, Tk, causal_offset or 0, 1.0 / math.sqrt(D),
                     BLOCK_M=block_m, BLOCK_N=block_n, D=D,
                     CAUSAL=causal_offset is not None)
    return o
