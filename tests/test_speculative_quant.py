import torch

from tinylm.model import ModelConfig, TinyLM, generate
from tinylm.quant import quantize_int8, weight_bytes
from tinylm.speculative import speculative_generate

TCFG = ModelConfig(vocab_size=97, d_model=64, n_layers=3, n_heads=4, d_ff=160, max_seq_len=128)
DCFG = ModelConfig(vocab_size=97, d_model=32, n_layers=1, n_heads=2, d_ff=64, max_seq_len=128)


def _models():
    torch.manual_seed(0)
    t = TinyLM(TCFG).double().eval()
    torch.manual_seed(1)
    d = TinyLM(DCFG).double().eval()
    return t, d


def test_greedy_speculative_equals_target_greedy():
    t, d = _models()
    prompt = [3, 14, 15, 92, 65]
    ref = generate(t, prompt, 40, temperature=0)
    for k in (1, 3, 5):
        out, stats = speculative_generate(t, d, prompt, 40, k=k, temperature=0)
        assert out == ref
        assert stats.target_calls <= 40


def test_draft_equal_to_target_accepts_everything():
    t, _ = _models()
    out, stats = speculative_generate(t, t, [1, 2, 3], 30, k=4, temperature=0.8,
                                      generator=torch.Generator().manual_seed(0))
    assert stats.acceptance_rate == 1.0
    assert len(out) == 30


def test_speculative_sampling_matches_target_distribution():
    from tinylm.model import filtered_probs
    t, d = _models()
    prompt = [5, 6, 7]
    with torch.no_grad():
        logits, _ = t(torch.tensor([prompt]))
    p = filtered_probs(logits[:, -1], 1.0, None, None)[0]
    g = torch.Generator().manual_seed(0)
    counts = torch.zeros(97, dtype=torch.float64)
    n = 3000
    for _ in range(n):
        out, _ = speculative_generate(t, d, prompt, 1, k=2, temperature=1.0, top_k=None,
                                      top_p=None, generator=g)
        counts[out[0]] += 1
    tv = 0.5 * (counts / n - p).abs().sum().item()
    assert tv < 0.08


def test_int8_quantization_close_and_smaller():
    torch.manual_seed(0)
    m = TinyLM(TCFG).eval()
    x = torch.randint(0, 97, (2, 40))
    with torch.no_grad():
        ref = m.forward_all_logits(x)
    before = weight_bytes(m)
    quantize_int8(m, torch.float32)
    with torch.no_grad():
        q = m.forward_all_logits(x)
    assert weight_bytes(m) < before * 0.6
    assert (q - ref).abs().max().item() < 0.05 * ref.abs().max().item()
    assert m.blocks[0].attn.wqkv_int8.dtype == torch.int8
