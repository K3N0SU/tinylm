import random

import pytest

from tinylm.tokenizer import BPETokenizer, pretokenize

CORPUS = [
    "Once upon a time, there was a little cat named Tom. Tom liked to play.",
    "The dog ran fast! It didn't stop until it saw the big red ball.",
    "She said, \"I'm happy.\" They're going to the park at 10:30 today.",
    "Numbers like 12345 and 3.14159 should survive, as should snake_case_names.",
] * 20

EDGE_CASES = [
    "",
    " ",
    "\n\n\n",
    "  leading and trailing spaces  ",
    "tabs\tand\r\nwindows newlines",
    "unicode: héllo wörld, 你好世界, Привет, مرحبا",
    "emoji 🙂👍🏽 and zero-width​joiner",
    "<|endoftext|> in the middle <|endoftext|>",
    "mixed__under_scores and !!!??? punctuation...",
    "'s 're contractions at the start, and Bob's ball",
]


@pytest.fixture(scope="module")
def tok():
    return BPETokenizer.train(CORPUS, vocab_size=380, special_tokens=["<|endoftext|>"])


def test_pretokenize_covers_every_character():
    for s in EDGE_CASES + CORPUS[:4]:
        assert "".join(pretokenize(s)) == s


def test_vocab_size(tok):
    assert tok.vocab_size == 380
    assert tok.special_id("<|endoftext|>") == 379


@pytest.mark.parametrize("text", EDGE_CASES + CORPUS[:4])
def test_round_trip(tok, text):
    assert tok.decode(tok.encode(text)) == text
    assert tok.decode(tok.encode_ordinary(text)) == text


def test_round_trip_random_bytes(tok):
    rng = random.Random(0)
    for _ in range(200):
        n = rng.randint(0, 60)
        s = "".join(chr(rng.choice([rng.randint(32, 126), rng.randint(0x80, 0x2FFF),
                                    rng.randint(0x1F300, 0x1F6FF), 10, 32]))
                    for _ in range(n))
        assert tok.decode(tok.encode(s)) == s


def test_merges_compress(tok):
    text = CORPUS[0]
    assert len(tok.encode(text)) < len(text.encode("utf-8")) / 2


def test_special_token_handling(tok):
    eot = tok.special_id("<|endoftext|>")
    ids = tok.encode("a<|endoftext|>b")
    assert ids.count(eot) == 1
    assert eot not in tok.encode("a<|endoftext|>b", allow_special=False)


def test_save_load(tok, tmp_path):
    p = tmp_path / "tok.json"
    tok.save(p)
    tok2 = BPETokenizer.load(p)
    assert tok2.merges == tok.merges
    for s in EDGE_CASES:
        assert tok2.encode(s) == tok.encode(s)


def test_training_is_deterministic():
    a = BPETokenizer.train(CORPUS, 350)
    b = BPETokenizer.train(CORPUS, 350)
    assert a.merges == b.merges


def _naive_bpe(texts, n_merges):
    from collections import Counter
    words = Counter()
    for t in texts:
        words.update(tuple(w.encode("utf-8")) for w in pretokenize(t))
    merges = []
    for m in range(n_merges):
        pairs = Counter()
        for w, f in words.items():
            for p in zip(w, w[1:]):
                pairs[p] += f
        if not pairs:
            break
        best = min(pairs.items(), key=lambda kv: (-kv[1], kv[0]))
        if best[1] < 2:
            break
        best = best[0]
        merges.append(best)
        new_id = 256 + m
        new_words = Counter()
        for w, f in words.items():
            out, i = [], 0
            while i < len(w):
                if i + 1 < len(w) and (w[i], w[i + 1]) == best:
                    out.append(new_id)
                    i += 2
                else:
                    out.append(w[i])
                    i += 1
            new_words[tuple(out)] += f
        words = new_words
    return merges


def test_incremental_training_matches_naive_reference():
    texts = CORPUS[:4] + EDGE_CASES + ["aaaaaaa bbbb aaaa abab abababab"] * 3
    fast = BPETokenizer.train(texts, 256 + 120)
    assert fast.merges == _naive_bpe(texts, 120)
