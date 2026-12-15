
from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

from .model import ModelConfig, TinyLM, generate
from .tokenizer import BPETokenizer

EOT = "<|endoftext|>"


def load_model(ckpt_path: str | Path, device: str):
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = TinyLM(ModelConfig(**ck["config"]))
    model.load_state_dict(ck["model"])
    return model.to(device).eval(), ck


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", default="Once upon a time")
    ap.add_argument("--ckpt", default="out/main/best.pt")
    ap.add_argument("--tokenizer", default="data/tokenizer.json")
    ap.add_argument("--max-new-tokens", type=int, default=200)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--n", type=int, default=1, help="number of samples")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    tok = BPETokenizer.load(args.tokenizer)
    model, _ = load_model(args.ckpt, args.device)
    gen = None
    if args.seed is not None:
        gen = torch.Generator(device=args.device).manual_seed(args.seed)
    eot = tok.special_id(EOT)
    prompt_ids = tok.encode(args.prompt)
    for i in range(args.n):
        t0 = time.time()
        out = generate(model, prompt_ids, args.max_new_tokens, args.temperature,
                       args.top_k, args.top_p, eos_id=eot, use_cache=not args.no_cache,
                       generator=gen)
        dt = time.time() - t0
        if out and out[-1] == eot:
            out = out[:-1]
        if args.n > 1:
            print(f"--- sample {i + 1} ({len(out)} tokens, {len(out) / dt:.0f} tok/s)")
        print(args.prompt + tok.decode(out))


if __name__ == "__main__":
    main()
