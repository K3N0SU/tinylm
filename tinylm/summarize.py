
import json
import math
import sys
from pathlib import Path


def main(run: str):
    run = Path(run)
    cfg = json.loads((run / "config.json").read_text())
    recs = [json.loads(l) for l in (run / "log.jsonl").read_text().splitlines()]
    train = [r for r in recs if "train_loss" in r]
    val = [r for r in recs if "val_loss" in r]
    last_train = train[-25:]
    tps = [r["tok_per_s"] for r in train[5:]]
    best = min(val, key=lambda r: r["val_loss"])
    out = {
        "params": cfg["params"],
        "model": cfg["model"],
        "steps": train[-1]["step"],
        "tokens_seen": train[-1]["tokens"],
        "final_train_loss_avg_last_500_steps": round(sum(r["train_loss"] for r in last_train) / len(last_train), 4),
        "final_val_loss": round(val[-1]["val_loss"], 4),
        "final_val_perplexity": round(math.exp(val[-1]["val_loss"]), 3),
        "best_val_loss": round(best["val_loss"], 4),
        "best_val_step": best["step"],
        "mean_train_tokens_per_s": round(sum(tps) / len(tps)),
        "wall_time_s": round(val[-1]["elapsed"]),
        "wall_time_h": round(val[-1]["elapsed"] / 3600, 2),
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main(sys.argv[1])
