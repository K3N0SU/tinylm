# tinylm

A small decoder-only language model written from scratch in PyTorch: byte-level
BPE tokenizer, transformer, training loop, KV-cached sampling, a Triton
attention kernel, speculative decoding and int8 weight quantization. It is
trained on TinyStories on a single RTX 4070 and writes short, mostly coherent
children's stories.

![The local web demo writing a story from a one-line prompt](docs/demo.png)

Nothing here uses `nn.Transformer`, Hugging Face model classes or a tokenizer
library. PyTorch is used for tensors, autograd, AdamW and
`F.scaled_dot_product_attention` (a hand-written attention path is included
and tested against it).

## What is in it

| File | What it does |
|---|---|
| `tinylm/tokenizer.py` | Byte-level BPE: regex pre-tokenization, merge training with incremental pair counts and a lazy max-heap, encode/decode, special tokens, save/load |
| `tinylm/model.py` | Token embedding tied with the output head, RoPE, multi-head or grouped-query causal attention, RMSNorm, SwiGLU MLP, KV cache, temperature / top-k / top-p sampling |
| `tinylm/triton_attn.py` | FlashAttention-style tiled causal attention forward kernel in Triton (online softmax, skips tiles above the diagonal, GQA, KV-cache offsets) |
| `tinylm/speculative.py` | Speculative decoding with a smaller draft model, exact rejection sampling, cache rollback |
| `tinylm/quant.py` | Int8 weight-only quantization (per-output-row absmax scales) |
| `tinylm/train.py` | bf16 autocast, AdamW, warmup + cosine LR, gradient clipping, eval, checkpoints, optional `torch.compile` |
| `tinylm/prepare.py` | Tokenizer training and dataset encoding (multiprocessing) |
| `tinylm/sweep.py` | Scaling sweep over model sizes, plus a GQA ablation |
| `tinylm/bench.py` | Attention kernel timings, generation speed, int8 and speculative decoding measurements |
| `tinylm/generate.py`, `tinylm/demo.py` | Sampling CLI, terminal REPL and a one-page local web demo |

## Results

The main model has 54.8M parameters: 10 layers, d_model 640, 10 heads, SwiGLU hidden size 1728, a
512-token context and an 8,192-token vocabulary. It trained for 9,000 steps of 64 sequences
(32 x 2 gradient accumulation), 295M tokens in total, which is about 1.26 passes over the training
split. Learning rate 8e-4 with 400 warmup steps and cosine decay to 1e-4, weight decay 0.1, bf16.

| | |
|---|---|
| Validation loss | 1.3615 nats/token (perplexity 3.90) |
| Training loss, last 500 steps | 1.297 |
| Throughput | 48k tokens/s on an RTX 4070 (12 GB) |
| Wall time | 1.8 h including evaluation |

![Training and validation loss](docs/loss_curve.png)

Validation loss was still falling at the end, so a longer run would help a little. The gap between
training and validation loss is small; the model is not memorising the stories.

[docs/samples.md](docs/samples.md) has five unedited samples, the first one generated for each
prompt. The stories are grammatical and mostly stay on topic for a paragraph or two. The usual
small-model problems show up: characters change names, and a few samples get stuck repeating one
sentence pattern.

### Scaling sweep

Five models trained on the same 60M tokens with the same schedule (`python -m tinylm.sweep`). All
numbers are from [docs/sweep.json](docs/sweep.json).

| Run | d_model | Layers | Heads (KV) | Params | Val loss | Val ppl | Train tok/s | Wall time |
|---|---|---|---|---|---|---|---|---|
| s1 | 256 | 4 | 4 (4) | 5.3M | 1.912 | 6.77 | 323k | 3.4 min |
| s2 | 384 | 6 | 6 (6) | 13.8M | 1.744 | 5.72 | 153k | 7.1 min |
| s3 | 512 | 8 | 8 (8) | 29.9M | 1.666 | 5.29 | 77k | 14.1 min |
| s3-gqa2 | 512 | 8 | 8 (2) | 26.7M | 1.662 | 5.27 | 90k | 12.3 min |
| s4 | 640 | 10 | 10 (10) | 54.8M | 1.610 | 5.00 | 61k | 18.1 min |

![Validation loss against parameters](docs/scaling.png)

At a fixed 60M tokens, validation loss follows roughly L ∝ N^-0.073 over this range. The returns
shrink with size because the bigger models are further from having seen enough data: the same 54.8M
model reaches 1.36 when it gets 295M tokens instead of 60M. Cutting the KV heads from 8 to 2 in s3
lost nothing in loss (1.662 against 1.666), saved 11% of the parameters and trained 17% faster.

### Inference measurements

From `python -m tinylm.bench --draft out/sweep/s1/best.pt` on the RTX 4070, written to
[docs/bench.json](docs/bench.json).

**Attention forward pass** (batch 8, 10 heads, head dim 64, bf16, causal):

| Sequence length | Triton kernel | PyTorch SDPA | Plain matmul + softmax | Max abs diff vs SDPA |
|---|---|---|---|---|
| 256 | 0.058 ms | 0.056 ms | 0.408 ms | 0.002 |
| 512 | 0.111 ms | 0.113 ms | 2.12 ms | 0.002 |
| 1024 | 0.300 ms | 0.330 ms | 8.06 ms | 0.004 |
| 2048 | 1.00 ms | 1.10 ms | 31.4 ms | 0.004 |
| 4096 | 3.34 ms | 3.95 ms | out of memory | 0.002 |

The Triton kernel ties SDPA at short lengths and is 9 to 15% faster from 1,024 tokens up. At 4,096 tokens the plain version runs out of memory because it builds the full score matrix.

**Generation**: about 120 to 145 tokens/s on one sequence for every attention path. At this model
size one token is bound by kernel launch overhead, not attention, so the faster kernel does not
show up here.

**Int8 weights**: the weights shrink from 104.6 MB to 57.5 MB, and validation loss is unchanged to four decimals (1.3615). Generation is slower (98 against 147 tokens/s) because the int8 path dequantizes in plain PyTorch instead of a fused kernel. Greedy output agrees with the bf16 model on 56.5% of the first 200 tokens. Once one near-tied token flips, the rest of the text diverges.

**Speculative decoding** with the 5.3M s1 model drafting for the 54.8M model:

| Temperature | Draft length k | Acceptance rate | Speedup |
|---|---|---|---|
| 0 | 2 | 66% | 1.04x |
| 0 | 4 | 52% | 0.98x |
| 0 | 8 | 34% | 0.79x |
| 0.8 | 2 | 64% | 0.93x |
| 0.8 | 8 | 32% | 0.70x |

Speculative decoding gives almost no speedup here. The target model is so small that a forward
pass costs about the same as the draft's, so there is little to save. The method pays off when the target is
much slower than the draft. In bf16, the greedy speculative output is not token-for-token equal to plain greedy decoding. Verifying several tokens in one pass gives slightly different rounding than one token at a time, and that flips near-tied tokens. The tests check exact equality in fp32, where it holds.

### Data

TinyStories (Eldan and Li, 2023), from the Hugging Face parquet files.

| | |
|---|---|
| Training stories | 1,059,779 (234.3M tokens) |
| Validation stories | 21,990 (4.69M tokens) |
| Tokenizer | trained on 200,000 stories in 8.9 s; 4.08 bytes per token on the training split |

## Run it

Python 3.11+ and a CUDA build of PyTorch that matches your driver, for example
`pip install torch --index-url https://download.pytorch.org/whl/cu130`. Then:

```
pip install -r requirements.txt
```

Put the TinyStories parquet files (`train-*.parquet`, `validation-*.parquet`) in `data/raw`, then:

```
python -m tinylm.prepare
python -m tinylm.train --out out/main --d-model 640 --n-layers 10 --n-heads 10 --d-ff 1728 --lr 8e-4 --warmup 400 --max-steps 9000
python -m tinylm.generate --prompt "Once upon a time" --n 3
python -m tinylm.demo --web
```

`--resume` continues a run from its last checkpoint. `--n-kv-heads` turns on grouped-query attention
and `--compile` turns on `torch.compile`.

## Tests

```
pytest
```

56 tests: the tokenizer (round trips on edge cases and random bytes, save/load, deterministic training, and
the fast incremental merge trainer against a naive reference), the model (no attention to future tokens,
KV-cache generation matches full recomputation, RoPE, sampling filters), the Triton kernel against reference
attention in fp16 and bf16, speculative decoding (greedy output equals the target model, sampled output
matches its distribution) and int8 quantization error. The Triton tests skip when there is no GPU.

## License

MIT. See [LICENSE](LICENSE).
