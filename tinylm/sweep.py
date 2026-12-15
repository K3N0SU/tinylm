
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUNS = [
    ("s1", 256, 4, 4, None, 704),
    ("s2", 384, 6, 6, None, 1024),
    ("s3", 512, 8, 8, None, 1408),
    ("s3-gqa2", 512, 8, 8, 2, 1408),
    ("s4", 640, 10, 10, None, 1728),
]


def last_val(log: Path):
    val = None
    tps = []
    for line in log.read_text().splitlines():
        r = json.loads(line)
        if "val_loss" in r:
            val = r
        if "tok_per_s" in r:
            tps.append(r["tok_per_s"])
    tps = tps[len(tps) // 5:]
    return val, sum(tps) / len(tps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=float, default=60e6)
    ap.add_argument("--out", default="out/sweep")
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--plot-only", action="store_true")
    ap.add_argument("--compile", action="store_true")
    args = ap.parse_args()
    tokens_per_step = 32 * 2 * 512
    steps = int(args.tokens // tokens_per_step)

    for name, d, L, h, kv, ff in RUNS:
        if args.plot_only or (args.only and name not in args.only):
            continue
        cmd = [sys.executable, "-m", "tinylm.train", "--out", f"{args.out}/{name}",
               "--d-model", str(d), "--n-layers", str(L), "--n-heads", str(h),
               "--d-ff", str(ff), "--max-steps", str(steps), "--warmup", "200",
               "--lr", "1e-3", "--eval-every", str(max(200, steps // 6)), "--light"]
        if kv:
            cmd += ["--n-kv-heads", str(kv)]
        if args.compile:
            cmd.append("--compile")
        print(" ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)

    rows = []
    for name, d, L, h, kv, ff in RUNS:
        run = Path(args.out) / name
        if not (run / "log.jsonl").exists():
            continue
        params = json.loads((run / "config.json").read_text())["params"]
        val, tps = last_val(run / "log.jsonl")
        rows.append({"name": name, "d_model": d, "layers": L, "heads": h, "kv_heads": kv or h,
                     "params": params, "tokens": val["tokens"], "val_loss": round(val["val_loss"], 4),
                     "val_ppl": round(math.exp(val["val_loss"]), 2),
                     "flops": 6 * params * val["tokens"], "train_tok_per_s": round(tps),
                     "wall_s": round(val["elapsed"])})
    Path("docs").mkdir(exist_ok=True)
    Path("docs/sweep.json").write_text(json.dumps(rows, indent=2))
    for r in rows:
        print(r)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    mha = [r for r in rows if r["kv_heads"] == r["heads"]]
    gqa = [r for r in rows if r["kv_heads"] != r["heads"]]
    for ax, key, label in ((axes[0], "params", "parameters"), (axes[1], "flops", "training FLOPs (6ND)")):
        ax.plot([r[key] for r in mha], [r["val_loss"] for r in mha], "o-", label="MHA")
        for r in mha:
            ax.annotate(r["name"], (r[key], r["val_loss"]), textcoords="offset points", xytext=(4, 4))
        if gqa:
            ax.plot([r[key] for r in gqa], [r["val_loss"] for r in gqa], "s", color="C3",
                    label="GQA (2 KV heads)")
        ax.set_xscale("log")
        ax.set_xlabel(label)
        ax.set_ylabel("validation loss")
        ax.grid(alpha=0.3, which="both")
        ax.legend()
    fig.suptitle(f"Same data, {rows[0]['tokens'] / 1e6:.0f}M training tokens per model")
    fig.tight_layout()
    fig.savefig("docs/scaling.png", dpi=120)
    print("wrote docs/scaling.png")


if __name__ == "__main__":
    main()
