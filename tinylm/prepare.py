
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from .tokenizer import BPETokenizer

EOT = "<|endoftext|>"
_TOK: BPETokenizer | None = None


def read_stories(files: list[Path]) -> list[str]:
    out = []
    for f in files:
        col = pq.read_table(f, columns=["text"]).column("text").to_pylist()
        out.extend(s.strip() for s in col if s and s.strip())
    return out


def _init(tok_path: str):
    global _TOK
    _TOK = BPETokenizer.load(tok_path)


def _encode_chunk(stories: list[str]) -> np.ndarray:
    eot = _TOK.special_id(EOT)
    ids: list[int] = []
    for s in stories:
        ids.extend(_TOK.encode_ordinary(s))
        ids.append(eot)
    return np.asarray(ids, dtype=np.uint16)


def encode_all(stories: list[str], tok_path: Path, out_path: Path, workers: int) -> int:
    chunk = 2000
    chunks = [stories[i:i + chunk] for i in range(0, len(stories), chunk)]
    total = 0
    with mp.Pool(workers, initializer=_init, initargs=(str(tok_path),)) as pool, \
            open(out_path, "wb") as f:
        for arr in pool.imap(_encode_chunk, chunks, chunksize=1):
            arr.tofile(f)
            total += len(arr)
    return total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data")
    ap.add_argument("--vocab", type=int, default=8192)
    ap.add_argument("--tok-train-stories", type=int, default=200_000)
    ap.add_argument("--workers", type=int, default=max(1, mp.cpu_count() - 4))
    args = ap.parse_args()

    raw = Path(args.raw)
    out = Path(args.out)
    train_files = sorted(raw.glob("train-*.parquet"))
    val_files = sorted(raw.glob("validation-*.parquet"))
    train = read_stories(train_files)
    val = read_stories(val_files)
    print(f"stories: train={len(train)} val={len(val)}")

    t0 = time.time()
    tok = BPETokenizer.train(train[:args.tok_train_stories], args.vocab, [EOT], verbose=True)
    tok_time = time.time() - t0
    tok_path = out / "tokenizer.json"
    tok.save(tok_path)
    print(f"tokenizer: vocab={tok.vocab_size} trained in {tok_time:.0f}s")

    t0 = time.time()
    n_train = encode_all(train, tok_path, out / "train.bin", args.workers)
    n_val = encode_all(val, tok_path, out / "val.bin", args.workers)
    enc_time = time.time() - t0
    train_bytes = sum(len(s.encode("utf-8")) for s in train)
    stats = {
        "train_stories": len(train), "val_stories": len(val),
        "train_tokens": n_train, "val_tokens": n_val,
        "vocab_size": tok.vocab_size,
        "tokenizer_train_stories": min(args.tok_train_stories, len(train)),
        "tokenizer_train_seconds": round(tok_time, 1),
        "encode_seconds": round(enc_time, 1),
        "train_bytes_per_token": round(train_bytes / n_train, 3),
    }
    (out / "prepare_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
