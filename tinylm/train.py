
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from .model import ModelConfig, TinyLM


def get_batch(data: np.ndarray, batch: int, seq: int, device, gen: np.random.Generator):
    ix = gen.integers(0, len(data) - seq - 1, size=batch)
    x = np.stack([data[i:i + seq] for i in ix]).astype(np.int64)
    y = np.stack([data[i + 1:i + 1 + seq] for i in ix]).astype(np.int64)
    x = torch.from_numpy(x).pin_memory().to(device, non_blocking=True)
    y = torch.from_numpy(y).pin_memory().to(device, non_blocking=True)
    return x, y


def lr_at(step: int, max_lr: float, min_lr: float, warmup: int, total: int) -> float:
    if step < warmup:
        return max_lr * (step + 1) / warmup
    if step >= total:
        return min_lr
    progress = (step - warmup) / max(1, total - warmup)
    return min_lr + 0.5 * (max_lr - min_lr) * (1 + math.cos(math.pi * progress))


@torch.no_grad()
def evaluate(model, data, batch, seq, device, iters, seed=1234):
    model.eval()
    gen = np.random.default_rng(seed)
    losses = []
    for _ in range(iters):
        x, y = get_batch(data, batch, seq, device, gen)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    return float(np.mean(losses))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="out/run")
    ap.add_argument("--d-model", type=int, default=512)
    ap.add_argument("--n-layers", type=int, default=8)
    ap.add_argument("--n-heads", type=int, default=8)
    ap.add_argument("--n-kv-heads", type=int, default=None, help="< n-heads for GQA")
    ap.add_argument("--compile", action="store_true", help="torch.compile the model")
    ap.add_argument("--d-ff", type=int, default=1408)
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--min-lr", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--max-steps", type=int, default=10000)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--eval-iters", type=int, default=50)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--light", action="store_true",
                    help="only keep best.pt, without optimizer state (saves disk)")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = "cuda"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    data_dir = Path(args.data)
    train_data = np.memmap(data_dir / "train.bin", dtype=np.uint16, mode="r")
    val_data = np.memmap(data_dir / "val.bin", dtype=np.uint16, mode="r")
    vocab = json.loads((data_dir / "tokenizer.json").read_text())
    vocab_size = 256 + len(vocab["merges"]) + len(vocab["special_tokens"])

    cfg = ModelConfig(vocab_size=vocab_size, d_model=args.d_model, n_layers=args.n_layers,
                      n_heads=args.n_heads, n_kv_heads=args.n_kv_heads, d_ff=args.d_ff,
                      max_seq_len=args.seq)
    model = TinyLM(cfg).to(device)
    fwd = torch.compile(model) if args.compile else model
    n_params = model.num_params()
    print(f"params: {n_params / 1e6:.2f}M")

    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.wd},
                             {"params": no_decay, "weight_decay": 0.0}],
                            lr=args.lr, betas=(0.9, 0.95), fused=True)

    step = 0
    best_val = float("inf")
    elapsed_prev = 0.0
    tokens_per_step = args.batch * args.accum * args.seq
    log_path = out / "log.jsonl"
    if args.resume and (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location=device)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        step = ck["step"]
        best_val = ck.get("best_val", best_val)
        elapsed_prev = ck.get("elapsed", 0.0)
        print(f"resumed at step {step}")
    elif log_path.exists():
        log_path.unlink()

    def save(name, val_loss):
        if args.light and name != "best.pt":
            return
        with_opt = name == "last.pt"
        torch.save({"model": model.state_dict(), "opt": opt.state_dict() if with_opt else None,
                    "step": step,
                    "config": cfg.to_dict(), "best_val": best_val, "val_loss": val_loss,
                    "elapsed": elapsed_prev + time.time() - t_start,
                    "args": vars(args)}, out / name)

    (out / "config.json").write_text(json.dumps({"model": cfg.to_dict(), "args": vars(args),
                                                 "params": n_params}, indent=2))
    gen = np.random.default_rng(args.seed + step)
    logf = open(log_path, "a")
    t_start = time.time()
    t_last = time.time()
    model.train()
    while step < args.max_steps:
        lr = lr_at(step, args.lr, args.min_lr, args.warmup, args.max_steps)
        for g in opt.param_groups:
            g["lr"] = lr
        loss_acc = 0.0
        for _ in range(args.accum):
            x, y = get_batch(train_data, args.batch, args.seq, device, gen)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, loss = fwd(x, y)
            (loss / args.accum).backward()
            loss_acc += loss.item() / args.accum
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1

        if step % args.log_every == 0:
            torch.cuda.synchronize()
            dt = time.time() - t_last
            t_last = time.time()
            tps = tokens_per_step * args.log_every / dt
            rec = {"step": step, "train_loss": loss_acc, "lr": lr, "grad_norm": gnorm,
                   "tokens": step * tokens_per_step, "tok_per_s": tps,
                   "elapsed": elapsed_prev + time.time() - t_start}
            logf.write(json.dumps(rec) + "\n")
            logf.flush()
            print(f"step {step} loss {loss_acc:.4f} lr {lr:.2e} gnorm {gnorm:.2f} "
                  f"{tps / 1e3:.0f}k tok/s", flush=True)

        if step % args.eval_every == 0 or step == args.max_steps:
            val_loss = evaluate(fwd, val_data, args.batch, args.seq, device, args.eval_iters)
            rec = {"step": step, "val_loss": val_loss, "tokens": step * tokens_per_step,
                   "elapsed": elapsed_prev + time.time() - t_start}
            logf.write(json.dumps(rec) + "\n")
            logf.flush()
            print(f"== step {step} val_loss {val_loss:.4f} ppl {math.exp(val_loss):.2f}", flush=True)
            if val_loss < best_val:
                best_val = val_loss
                save("best.pt", val_loss)
            save("last.pt", val_loss)
            t_last = time.time()

    logf.close()
    print(f"done. best val loss {best_val:.4f}, wall {elapsed_prev + time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
