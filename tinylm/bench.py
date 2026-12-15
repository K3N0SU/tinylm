
from __future__ import annotations

import argparse
import copy
import json
import math
import statistics
import time
from pathlib import Path

import numpy as np
import torch

from .generate import load_model
from .model import generate, plain_attention
from .quant import quantize_int8, weight_bytes
from .speculative import speculative_generate
from .tokenizer import BPETokenizer
from .train import evaluate

PROMPTS = ["Once upon a time, there was a little girl named Lily.",
           "Tom had a big red ball. One day,",
           "The sun was shining and the birds were singing.",
           "Sara and her mom went to the park."]


def timeit(fn, reps=10):
    fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts)


def bench_attention():
    from torch.nn.functional import scaled_dot_product_attention as sdpa
    from .triton_attn import flash_attention
    rows = []
    B, H, D = 8, 10, 64
    for T in (256, 512, 1024, 2048, 4096):
        q, k, v = (torch.randn(B, H, T, D, device="cuda", dtype=torch.bfloat16) for _ in range(3))
        r = {"T": T, "batch": B, "heads": H, "head_dim": D}
        r["triton_ms"] = timeit(lambda: flash_attention(q, k, v, 0)) * 1e3
        r["sdpa_ms"] = timeit(lambda: sdpa(q, k, v, is_causal=True)) * 1e3
        if T <= 2048:
            r["plain_ms"] = timeit(lambda: plain_attention(q, k, v, 0), reps=5) * 1e3
        out_t = flash_attention(q, k, v, 0).float()
        out_s = sdpa(q, k, v, is_causal=True).float()
        r["max_abs_diff_vs_sdpa"] = (out_t - out_s).abs().max().item()
        rows.append({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
        print(rows[-1], flush=True)
    return rows


def gen_speed(model, tok, n_new=200, use_cache=True, reps=3):
    ids = tok.encode(PROMPTS[0])
    g = torch.Generator(device="cuda").manual_seed(0)

    def run():
        return generate(model, ids, n_new, temperature=0, use_cache=use_cache, generator=g)
    run()
    ts = []
    for _ in range(reps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = run()
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
    return len(out) / statistics.median(ts), out


@torch.no_grad()
def full_val_loss(model, val, seq, batch=32):
    n = (len(val) - 1) // seq
    tot, cnt = 0.0, 0
    for i in range(0, n, batch):
        idx = range(i, min(n, i + batch))
        x = torch.from_numpy(np.stack([val[j * seq:j * seq + seq] for j in idx]).astype(np.int64)).cuda()
        y = torch.from_numpy(np.stack([val[j * seq + 1:j * seq + seq + 1] for j in idx]).astype(np.int64)).cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, loss = model(x, y)
        tot += loss.item() * x.numel()
        cnt += x.numel()
    return tot / cnt, cnt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="out/main/best.pt")
    ap.add_argument("--draft", default="out/sweep/s1/best.pt")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="docs/bench.json")
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    tok = BPETokenizer.load(Path(args.data) / "tokenizer.json")
    val = np.memmap(Path(args.data) / "val.bin", dtype=np.uint16, mode="r")
    res = {}

    res["attention_forward"] = bench_attention()

    model, ck = load_model(args.ckpt, "cuda")
    model = model.to(torch.bfloat16)
    seq = model.cfg.max_seq_len
    res["model"] = {"params": model.num_params(), "config": model.cfg.to_dict(), "step": ck["step"]}
    fl, ntok = full_val_loss(model, val, seq)
    res["full_validation"] = {"loss": round(fl, 4), "perplexity": round(math.exp(fl), 3), "tokens": ntok}
    print(res["full_validation"], flush=True)

    rows = []
    ref_out = None
    for impl in ("sdpa", "triton", "plain"):
        model.attn_impl = impl
        for cache in (True, False):
            tps, out = gen_speed(model, tok, use_cache=cache)
            ref_out = ref_out or out
            rows.append({"attn": impl, "kv_cache": cache, "tokens_per_s": round(tps, 1),
                         "same_tokens_as_sdpa_cached": out == ref_out})
            print(rows[-1], flush=True)
    model.attn_impl = "sdpa"
    res["generation"] = rows

    bf16_bytes = weight_bytes(model)
    bf16_loss = evaluate(model, val, 16, seq, "cuda", 100)
    bf16_tps, bf16_out = gen_speed(model, tok)
    qmodel = quantize_int8(copy.deepcopy(model), torch.bfloat16)
    q_bytes = weight_bytes(qmodel)
    q_loss = evaluate(qmodel, val, 16, seq, "cuda", 100)
    q_tps, q_out = gen_speed(qmodel, tok)
    agree = sum(a == b for a, b in zip(bf16_out, q_out)) / len(bf16_out)
    res["int8"] = {"bf16_weight_mb": round(bf16_bytes / 2**20, 1), "int8_weight_mb": round(q_bytes / 2**20, 1),
                   "bf16_val_loss": round(bf16_loss, 4), "int8_val_loss": round(q_loss, 4),
                   "bf16_val_ppl": round(math.exp(bf16_loss), 3), "int8_val_ppl": round(math.exp(q_loss), 3),
                   "bf16_tokens_per_s": round(bf16_tps, 1), "int8_tokens_per_s": round(q_tps, 1),
                   "greedy_token_agreement_200": round(agree, 3)}
    print(res["int8"], flush=True)
    del qmodel

    if Path(args.draft).exists():
        draft, dck = load_model(args.draft, "cuda")
        draft = draft.to(torch.bfloat16)
        spec = {"draft_params": draft.num_params(), "target_params": model.num_params(), "runs": []}
        n_new = 200
        for temp in (0.0, 0.8):
            for k in (2, 3, 4, 6, 8):
                tot_tok, tot_t, acc, prop, same = 0, 0.0, 0, 0, True
                base_tok, base_t = 0, 0.0
                for i, p in enumerate(PROMPTS):
                    ids = tok.encode(p)
                    g1 = torch.Generator(device="cuda").manual_seed(i)
                    g2 = torch.Generator(device="cuda").manual_seed(i)
                    speculative_generate(model, draft, ids, 16, k=k, temperature=temp, generator=g1)
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    out, st = speculative_generate(model, draft, ids, n_new, k=k, temperature=temp,
                                                   top_k=50, top_p=0.95, generator=g1)
                    torch.cuda.synchronize()
                    tot_t += time.perf_counter() - t0
                    tot_tok += len(out)
                    acc += st.accepted
                    prop += st.proposed
                    t0 = time.perf_counter()
                    ref = generate(model, ids, len(out), temperature=temp, top_k=50, top_p=0.95,
                                   generator=g2)
                    torch.cuda.synchronize()
                    base_t += time.perf_counter() - t0
                    base_tok += len(ref)
                    if temp == 0:
                        same = same and ref == out
                row = {"temperature": temp, "k": k, "acceptance_rate": round(acc / prop, 3),
                       "spec_tokens_per_s": round(tot_tok / tot_t, 1),
                       "plain_tokens_per_s": round(base_tok / base_t, 1),
                       "speedup": round((tot_tok / tot_t) / (base_tok / base_t), 2)}
                if temp == 0:
                    row["identical_to_greedy"] = same
                spec["runs"].append(row)
                print(row, flush=True)
        res["speculative"] = spec

    Path(args.out).write_text(json.dumps(res, indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
