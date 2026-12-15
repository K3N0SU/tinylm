import torch
import pytest

from tinylm.model import (KVCache, ModelConfig, TinyLM, apply_rope, generate, plain_attention,
                          rope_tables, sample_next)

CFG_MHA = ModelConfig(vocab_size=97, d_model=64, n_layers=2, n_heads=4, d_ff=160, max_seq_len=64)
CFG_GQA = ModelConfig(vocab_size=97, d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, d_ff=160,
                      max_seq_len=64)


@pytest.fixture(params=[CFG_MHA, CFG_GQA], ids=["mha", "gqa"])
def model(request):
    global CFG
    CFG = request.param
    torch.manual_seed(0)
    return TinyLM(CFG).double().eval()


CFG = CFG_MHA


def test_shapes(model):
    x = torch.randint(0, CFG.vocab_size, (3, 17))
    logits, loss = model(x, x)
    assert logits.shape == (3, 17, CFG.vocab_size)
    assert loss.ndim == 0
    last, none = model(x)
    assert last.shape == (3, 1, CFG.vocab_size) and none is None


def test_weight_tying_and_param_count(model):
    names = [n for n, _ in model.named_parameters()]
    assert not any("head" in n for n in names)
    d, f, L, V = CFG.d_model, CFG.d_ff, CFG.n_layers, CFG.vocab_size
    kvd = CFG.kv_heads * (d // CFG.n_heads)
    expected = V * d + L * (2 * d * d + 2 * d * kvd + 3 * d * f + 2 * d) + d
    assert model.num_params() == expected


def test_no_future_leakage(model):
    torch.manual_seed(1)
    x = torch.randint(0, CFG.vocab_size, (1, 20))
    for impl in ("sdpa", "plain"):
        model.attn_impl = impl
        base = model.forward_all_logits(x)
        for t in (5, 12, 19):
            y = x.clone()
            y[0, t] = (y[0, t] + 1) % CFG.vocab_size
            out = model.forward_all_logits(y)
            assert torch.allclose(out[:, :t], base[:, :t], atol=1e-10)
            assert not torch.allclose(out[:, t], base[:, t])


def test_plain_attention_masks_future():
    q = torch.randn(1, 1, 4, 8, dtype=torch.float64)
    k = torch.randn(1, 1, 4, 8, dtype=torch.float64)
    v = torch.eye(4, 8, dtype=torch.float64)[None, None]
    out = plain_attention(q, k, v, causal_offset=0)
    assert torch.allclose(out[0, 0, 0], v[0, 0, 0])
    for i in range(4):
        assert torch.all(out[0, 0, i, i + 1:4] == 0)


@pytest.mark.parametrize("offset", [0, 3])
def test_sdpa_matches_plain(model, offset):
    torch.manual_seed(2)
    x = torch.randint(0, CFG.vocab_size, (2, 16))
    model.attn_impl = "sdpa"
    a = model.forward_all_logits(x)
    model.attn_impl = "plain"
    b = model.forward_all_logits(x)
    assert torch.allclose(a, b, atol=1e-9)
    outs = {}
    for impl in ("sdpa", "plain"):
        model.attn_impl = impl
        cache = KVCache(CFG, 2, "cpu", torch.float64)
        if offset:
            model(x[:, :offset], cache=cache)
        logits, _ = model(x[:, offset:], cache=cache)
        outs[impl] = logits
    assert torch.allclose(outs["sdpa"], outs["plain"], atol=1e-9)


def test_kv_cache_matches_full_recompute(model):
    torch.manual_seed(3)
    x = torch.randint(0, CFG.vocab_size, (1, 30))
    full = model.forward_all_logits(x)
    cache = KVCache(CFG, 1, "cpu", torch.float64)
    model(x[:, :10], cache=cache)
    for t in range(10, 30):
        step_logits, _ = model(x[:, t:t + 1], cache=cache)
        assert torch.allclose(step_logits[0, -1], full[0, t], atol=1e-9)


def test_cached_generation_equals_uncached(model):
    prompt = [5, 17, 42, 3]
    a = generate(model, prompt, 25, temperature=0, use_cache=True)
    b = generate(model, prompt, 25, temperature=0, use_cache=False)
    assert a == b and len(a) == 25
    g1 = torch.Generator().manual_seed(7)
    g2 = torch.Generator().manual_seed(7)
    a = generate(model, prompt, 25, temperature=0.9, top_k=20, top_p=0.9, use_cache=True, generator=g1)
    b = generate(model, prompt, 25, temperature=0.9, top_k=20, top_p=0.9, use_cache=False, generator=g2)
    assert a == b


def test_rope_preserves_norm_and_is_relative():
    cos, sin = rope_tables(8, 32, 10000.0)
    q = torch.randn(1, 1, 1, 8, dtype=torch.float64)
    k = torch.randn(1, 1, 1, 8, dtype=torch.float64)
    r = apply_rope(q, cos[5:6].double(), sin[5:6].double())
    assert torch.allclose(r.norm(), q.norm())

    def dot(m, n):
        qm = apply_rope(q, cos[m:m + 1].double(), sin[m:m + 1].double())
        kn = apply_rope(k, cos[n:n + 1].double(), sin[n:n + 1].double())
        return (qm * kn).sum()

    assert torch.allclose(dot(7, 3), dot(14, 10))


def test_sampling_filters():
    logits = torch.tensor([[10.0, 9.0, 1.0, 0.0, -5.0]])
    g = torch.Generator().manual_seed(0)
    for _ in range(200):
        assert sample_next(logits, 1.0, top_k=2, generator=g).item() in (0, 1)
    for _ in range(50):
        assert sample_next(logits, 1.0, top_p=0.5, generator=g).item() == 0
    assert sample_next(logits, 0.0).item() == 0
