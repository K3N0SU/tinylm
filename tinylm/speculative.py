
from __future__ import annotations

from dataclasses import dataclass

import torch

from .model import KVCache, TinyLM, filtered_probs


@dataclass
class SpecStats:
    proposed: int = 0
    accepted: int = 0
    target_calls: int = 0

    @property
    def acceptance_rate(self) -> float:
        return self.accepted / max(1, self.proposed)


@torch.no_grad()
def speculative_generate(target: TinyLM, draft: TinyLM, prompt_ids: list[int],
                         max_new_tokens: int, k: int = 4, temperature: float = 0.8,
                         top_k: int | None = 50, top_p: float | None = 0.95,
                         eos_id: int | None = None,
                         generator: torch.Generator | None = None):
    device = target.tok_emb.device
    greedy = temperature <= 0
    max_len = min(target.cfg.max_seq_len, draft.cfg.max_seq_len)
    max_new_tokens = min(max_new_tokens, max_len - len(prompt_ids) - k - 1)
    tc = KVCache(target.cfg, 1, device, target.tok_emb.dtype)
    dc = KVCache(draft.cfg, 1, device, draft.tok_emb.dtype)
    stats = SpecStats()

    prefix = torch.tensor([prompt_ids[:-1]], device=device)
    if prefix.shape[1]:
        target(prefix, cache=tc)
        draft(prefix, cache=dc)
    cur = prompt_ids[-1]
    out: list[int] = []

    def dist(logits):
        return filtered_probs(logits, temperature, top_k, top_p)

    while len(out) < max_new_tokens:
        base = tc.pos
        drafts, qs = [], []
        tok = cur
        for _ in range(k):
            lg, _ = draft(torch.tensor([[tok]], device=device), cache=dc)
            lg = lg[0, -1]
            if greedy:
                tok = int(lg.argmax())
            else:
                q = dist(lg[None])[0]
                tok = int(torch.multinomial(q, 1, generator=generator))
                qs.append(q)
            drafts.append(tok)
        x = torch.tensor([[cur] + drafts], device=device)
        tl, _ = target(x, cache=tc, all_logits=True)
        tl = tl[0]
        stats.target_calls += 1
        stats.proposed += k
        n_acc = 0
        new_tok = None
        for i, d in enumerate(drafts):
            if greedy:
                t_best = int(tl[i].argmax())
                if t_best == d:
                    n_acc += 1
                    continue
                new_tok = t_best
                break
            p = dist(tl[i][None])[0]
            q = qs[i]
            r = torch.rand((), device=device, generator=generator)
            if r * q[d] <= p[d]:
                n_acc += 1
                continue
            resid = torch.clamp(p - q, min=0)
            resid = resid / resid.sum()
            new_tok = int(torch.multinomial(resid, 1, generator=generator))
            break
        if new_tok is None:
            last = tl[k]
            new_tok = (int(last.argmax()) if greedy
                       else int(torch.multinomial(dist(last[None])[0], 1, generator=generator)))
        stats.accepted += n_acc
        accepted = drafts[:n_acc] + [new_tok]
        tc.pos = base + 1 + n_acc
        if n_acc == k:
            draft(torch.tensor([[drafts[-1]]], device=device), cache=dc)
        dc.pos = base + 1 + n_acc
        stop = False
        for t in accepted:
            out.append(t)
            if (eos_id is not None and t == eos_id) or len(out) >= max_new_tokens:
                stop = True
                break
        if stop:
            break
        cur = new_tok
    return out, stats
