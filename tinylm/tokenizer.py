
from __future__ import annotations

import heapq
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

PRETOKEN_PATTERN = re.compile(
    r"'(?:s|t|re|ve|m|ll|d)(?![^\W\d_])"
    r"| ?[^\W\d_]+"
    r"| ?\d{1,3}"
    r"| ?_+"
    r"| ?[^\s\w]+"
    r"|\s+(?!\S)"
    r"|\s+"
)


def pretokenize(text: str) -> list[str]:
    return PRETOKEN_PATTERN.findall(text)


class BPETokenizer:
    def __init__(self, merges: list[tuple[int, int]] | None = None,
                 special_tokens: list[str] | None = None):
        self.merges: list[tuple[int, int]] = list(merges or [])
        self.special_tokens: list[str] = list(special_tokens or [])
        self._build()

    def _build(self) -> None:
        self.ranks = {pair: i for i, pair in enumerate(self.merges)}
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        for i, (a, b) in enumerate(self.merges):
            self.vocab[256 + i] = self.vocab[a] + self.vocab[b]
        base = 256 + len(self.merges)
        self.special_to_id = {s: base + i for i, s in enumerate(self.special_tokens)}
        self.id_to_special = {v: k for k, v in self.special_to_id.items()}
        if self.special_tokens:
            self._special_re = re.compile(
                "(" + "|".join(re.escape(s) for s in
                               sorted(self.special_tokens, key=len, reverse=True)) + ")")
        else:
            self._special_re = None
        self._cache: dict[str, list[int]] = {}

    @property
    def vocab_size(self) -> int:
        return 256 + len(self.merges) + len(self.special_tokens)

    def special_id(self, token: str) -> int:
        return self.special_to_id[token]

    @classmethod
    def train(cls, texts: Iterable[str], vocab_size: int,
              special_tokens: list[str] | None = None,
              verbose: bool = False) -> "BPETokenizer":
        special_tokens = list(special_tokens or [])
        n_merges = vocab_size - 256 - len(special_tokens)
        if n_merges < 0:
            raise ValueError("vocab_size too small")

        split_re = (re.compile("|".join(re.escape(s) for s in special_tokens))
                    if special_tokens else None)
        word_freq: Counter[str] = Counter()
        for text in texts:
            parts = split_re.split(text) if split_re else [text]
            for part in parts:
                word_freq.update(pretokenize(part))

        words: list[list[int]] = []
        freqs: list[int] = []
        for w, f in word_freq.items():
            words.append(list(w.encode("utf-8")))
            freqs.append(f)

        pair_counts: Counter[tuple[int, int]] = Counter()
        pair_where: dict[tuple[int, int], set[int]] = defaultdict(set)
        for wi, w in enumerate(words):
            f = freqs[wi]
            for p in zip(w, w[1:]):
                pair_counts[p] += f
                pair_where[p].add(wi)

        heap = [(-c, p) for p, c in pair_counts.items()]
        heapq.heapify(heap)

        merges: list[tuple[int, int]] = []
        for m in range(n_merges):
            best = None
            while heap:
                negc, p = heapq.heappop(heap)
                if pair_counts.get(p, 0) == -negc:
                    best = p
                    break
            if best is None or pair_counts[best] < 2:
                break
            new_id = 256 + len(merges)
            merges.append(best)
            a, b = best
            touched: set[tuple[int, int]] = set()
            for wi in list(pair_where.get(best, ())):
                w = words[wi]
                f = freqs[wi]
                for p in zip(w, w[1:]):
                    pair_counts[p] -= f
                    if pair_counts[p] <= 0:
                        del pair_counts[p]
                    pair_where[p].discard(wi)
                    touched.add(p)
                out = []
                i = 0
                while i < len(w):
                    if i + 1 < len(w) and w[i] == a and w[i + 1] == b:
                        out.append(new_id)
                        i += 2
                    else:
                        out.append(w[i])
                        i += 1
                words[wi] = out
                for p in zip(out, out[1:]):
                    pair_counts[p] += f
                    pair_where[p].add(wi)
                    touched.add(p)
            pair_where.pop(best, None)
            pair_counts.pop(best, None)
            for p in touched:
                c = pair_counts.get(p, 0)
                if c > 0:
                    heapq.heappush(heap, (-c, p))
            if verbose and (m + 1) % 500 == 0:
                print(f"  merge {m + 1}/{n_merges}")
        return cls(merges, special_tokens)

    def _encode_word(self, word: str) -> list[int]:
        cached = self._cache.get(word)
        if cached is not None:
            return cached
        ids = list(word.encode("utf-8"))
        ranks = self.ranks
        while len(ids) >= 2:
            best_rank = None
            best_i = -1
            for i in range(len(ids) - 1):
                r = ranks.get((ids[i], ids[i + 1]))
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank = r
                    best_i = i
            if best_rank is None:
                break
            pair = (ids[best_i], ids[best_i + 1])
            new_id = 256 + best_rank
            out = []
            i = 0
            while i < len(ids):
                if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
                    out.append(new_id)
                    i += 2
                else:
                    out.append(ids[i])
                    i += 1
            ids = out
        if len(self._cache) < 500_000:
            self._cache[word] = ids
        return ids

    def encode_ordinary(self, text: str) -> list[int]:
        out: list[int] = []
        for w in pretokenize(text):
            out.extend(self._encode_word(w))
        return out

    def encode(self, text: str, allow_special: bool = True) -> list[int]:
        if not allow_special or self._special_re is None:
            return self.encode_ordinary(text)
        out: list[int] = []
        for part in self._special_re.split(text):
            if not part:
                continue
            if part in self.special_to_id:
                out.append(self.special_to_id[part])
            else:
                out.extend(self.encode_ordinary(part))
        return out

    def decode_bytes(self, ids: Iterable[int]) -> bytes:
        chunks = []
        for i in ids:
            if i in self.id_to_special:
                chunks.append(self.id_to_special[i].encode("utf-8"))
            else:
                chunks.append(self.vocab[i])
        return b"".join(chunks)

    def decode(self, ids: Iterable[int]) -> str:
        return self.decode_bytes(ids).decode("utf-8", errors="replace")

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({
            "type": "byte-bpe",
            "pattern": PRETOKEN_PATTERN.pattern,
            "merges": self.merges,
            "special_tokens": self.special_tokens,
        }))

    @classmethod
    def load(cls, path: str | Path) -> "BPETokenizer":
        d = json.loads(Path(path).read_text())
        if d.get("pattern") != PRETOKEN_PATTERN.pattern:
            raise ValueError("tokenizer was saved with a different pre-token pattern")
        return cls([tuple(p) for p in d["merges"]], d["special_tokens"])
