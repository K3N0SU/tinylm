
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main(log_path: str, png_path: str):
    train, val = [], []
    for line in open(log_path):
        r = json.loads(line)
        if "train_loss" in r:
            train.append((r["tokens"] / 1e6, r["train_loss"]))
        if "val_loss" in r:
            val.append((r["tokens"] / 1e6, r["val_loss"]))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(*zip(*train), lw=0.8, alpha=0.6, label="train (per step)")
    ax.plot(*zip(*val), "o-", ms=3, label="validation")
    ax.set_xlabel("tokens seen (millions)")
    ax.set_ylabel("cross-entropy loss (nats/token)")
    ax.set_ylim(top=min(6.0, max(v for _, v in train)), bottom=min(v for _, v in val) - 0.2)
    ax.grid(alpha=0.3)
    ax.legend()
    ax.set_title("tinylm training on TinyStories")
    fig.tight_layout()
    fig.savefig(png_path, dpi=120)
    print(f"wrote {png_path}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
