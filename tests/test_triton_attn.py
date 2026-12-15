import pytest
import torch

from tinylm.model import KVCache, ModelConfig, TinyLM, plain_attention

triton_attn = pytest.importorskip("tinylm.triton_attn")
pytestmark = pytest.mark.skipif(not (torch.cuda.is_available() and triton_attn.HAVE_TRITON),
                                reason="needs CUDA + triton")


@pytest.mark.parametrize("B,H,Hkv,Tq,Tk,D", [
    (2, 4, 4, 128, 128, 64),
    (1, 8, 2, 200, 200, 64),
    (2, 4, 1, 1, 77, 32),
    (1, 4, 2, 37, 300, 64),
    (1, 2, 2, 513, 513, 128),
])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_flash_matches_reference(B, H, Hkv, Tq, Tk, D, dtype):
    torch.manual_seed(0)
    q = torch.randn(B, H, Tq, D, device="cuda", dtype=dtype)
    k = torch.randn(B, Hkv, Tk, D, device="cuda", dtype=dtype)
    v = torch.randn(B, Hkv, Tk, D, device="cuda", dtype=dtype)
    offset = Tk - Tq
    ref = plain_attention(q.double(), k.double(), v.double(), causal_offset=offset)
    out = triton_attn.flash_attention(q, k, v, causal_offset=offset)
    tol = 2e-2 if dtype == torch.bfloat16 else 4e-3
    assert (out.double() - ref).abs().max().item() < tol


def test_flash_no_mask():
    torch.manual_seed(1)
    q, k, v = (torch.randn(1, 2, 64, 64, device="cuda", dtype=torch.float16) for _ in range(3))
    ref = plain_attention(q.double(), k.double(), v.double(), causal_offset=None)
    out = triton_attn.flash_attention(q, k, v, causal_offset=None)
    assert (out.double() - ref).abs().max().item() < 4e-3


@pytest.mark.parametrize("kv_heads", [None, 2])
def test_model_logits_triton_vs_sdpa(kv_heads):
    cfg = ModelConfig(vocab_size=300, d_model=128, n_layers=2, n_heads=4, n_kv_heads=kv_heads,
                      d_ff=256, max_seq_len=256)
    torch.manual_seed(0)
    m = TinyLM(cfg).cuda().to(torch.bfloat16).eval()
    x = torch.randint(0, 300, (2, 150), device="cuda")
    with torch.no_grad():
        m.attn_impl = "sdpa"
        a = m.forward_all_logits(x).float()
        m.attn_impl = "triton"
        b = m.forward_all_logits(x).float()
        cache = KVCache(cfg, 2, "cuda", torch.bfloat16)
        m(x[:, :100], cache=cache)
        c, _ = m(x[:, 100:101], cache=cache)
    assert (a - b).abs().max().item() < 0.1
    assert (c[:, -1].float() - a[:, 100]).abs().max().item() < 0.1
