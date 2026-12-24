"""
Stage 1 unit tests: one group per function. CPU only, no downloads.

    python -m pytest tests/test_model_units.py -v
    python -m pytest tests/test_model_units.py -v -k rms_norm     # just one function
"""

import math

import pytest
import torch
import torch.nn.functional as F

from engine import model as M

torch.manual_seed(0)


# ---------------------------------------------------------------------------
# 1. rms_norm
# ---------------------------------------------------------------------------
def test_rms_norm_example():
    out = M.rms_norm(torch.tensor([[3.0, 4.0]]), torch.ones(2), eps=0.0)
    torch.testing.assert_close(out, torch.tensor([[3 / math.sqrt(12.5), 4 / math.sqrt(12.5)]]))


def test_rms_norm_matches_reference():
    x = torch.randn(2, 5, 16)
    w = torch.randn(16)
    ref = F.rms_norm(x, (16,), weight=w, eps=1e-5)
    torch.testing.assert_close(M.rms_norm(x, w, 1e-5), ref)


def test_rms_norm_eps_inside_sqrt():
    x = torch.zeros(1, 4)
    out = M.rms_norm(x, torch.ones(4), eps=1e-5)
    assert torch.isfinite(out).all()


def test_rms_norm_keeps_dtype():
    x = torch.randn(2, 3, 8, dtype=torch.bfloat16)
    w = torch.ones(8, dtype=torch.bfloat16)
    assert M.rms_norm(x, w, 1e-5).dtype == torch.bfloat16


# ---------------------------------------------------------------------------
# 2. precompute_rope
# ---------------------------------------------------------------------------
def test_rope_table_shape_and_dtype():
    cos, sin = M.precompute_rope(64, 100, 10000.0)
    assert cos.shape == (100, 64) and sin.shape == (100, 64)
    assert cos.dtype == torch.float32 and sin.dtype == torch.float32


def test_rope_table_values():
    cos, sin = M.precompute_rope(4, 5, 100.0)
    expected_angles = torch.tensor([2.0, 0.2, 2.0, 0.2])
    torch.testing.assert_close(cos[2], expected_angles.cos())
    torch.testing.assert_close(sin[2], expected_angles.sin())


def test_rope_table_position_zero():
    cos, sin = M.precompute_rope(8, 3, 10000.0)
    torch.testing.assert_close(cos[0], torch.ones(8))
    torch.testing.assert_close(sin[0], torch.zeros(8))


def test_rope_table_halves_identical():
    cos, sin = M.precompute_rope(16, 10, 10000.0)
    torch.testing.assert_close(cos[:, :8], cos[:, 8:])
    torch.testing.assert_close(sin[:, :8], sin[:, 8:])


# ---------------------------------------------------------------------------
# 3. rotate_half
# ---------------------------------------------------------------------------
def test_rotate_half_example():
    torch.testing.assert_close(M.rotate_half(torch.tensor([1.0, 2.0, 3.0, 4.0])), torch.tensor([-3.0, -4.0, 1.0, 2.0]))


def test_rotate_half_batched():
    x = torch.randn(2, 3, 5, 8)
    out = M.rotate_half(x)
    torch.testing.assert_close(out[..., :4], -x[..., 4:])
    torch.testing.assert_close(out[..., 4:], x[..., :4])


# ---------------------------------------------------------------------------
# 4. apply_rope
# ---------------------------------------------------------------------------
def _rope(x, max_pos=64, theta=10000.0):
    cos, sin = M.precompute_rope(x.shape[-1], max_pos, theta)
    t = x.shape[-2]
    return M.apply_rope(x, cos[:t], sin[:t])


def test_apply_rope_position_zero_is_identity():
    x = torch.randn(1, 2, 1, 8)
    torch.testing.assert_close(_rope(x), x)


def test_apply_rope_2d_is_a_rotation():
    # head_dim 2: the single pair (x1, x2) at position p rotates by p radians
    x = torch.tensor([1.0, 0.0]).expand(1, 1, 4, 2).clone()
    out = _rope(x)
    for p in range(4):
        torch.testing.assert_close(out[0, 0, p], torch.tensor([math.cos(p), math.sin(p)]))


def test_apply_rope_preserves_length():
    x = torch.randn(2, 3, 10, 16)
    torch.testing.assert_close(_rope(x).norm(dim=-1), x.norm(dim=-1))


def test_apply_rope_relative_position():
    d, max_pos = 16, 64
    cos, sin = M.precompute_rope(d, max_pos, 10000.0)
    q = torch.randn(d)
    k = torch.randn(d)

    def at(vec, p):
        return M.apply_rope(vec.view(1, 1, 1, d), cos[p:p + 1], sin[p:p + 1]).flatten()

    base = at(q, 7) @ at(k, 3)          # distance 4
    shifted = at(q, 37) @ at(k, 33)     # also distance 4
    torch.testing.assert_close(base, shifted, atol=1e-4, rtol=1e-4)


def test_apply_rope_keeps_dtype():
    x = torch.randn(1, 2, 3, 8, dtype=torch.bfloat16)
    assert _rope(x).dtype == torch.bfloat16


# ---------------------------------------------------------------------------
# 5. repeat_kv
# ---------------------------------------------------------------------------
def test_repeat_kv_shape():
    assert M.repeat_kv(torch.randn(2, 3, 5, 8), 3).shape == (2, 9, 5, 8)


def test_repeat_kv_order():
    x = torch.arange(3.0).view(1, 3, 1, 1)          # heads a=0, b=1, c=2
    out = M.repeat_kv(x, 3).flatten().tolist()
    assert out == [0, 0, 0, 1, 1, 1, 2, 2, 2]


def test_repeat_kv_one():
    x = torch.randn(1, 4, 2, 8)
    torch.testing.assert_close(M.repeat_kv(x, 1), x)


# ---------------------------------------------------------------------------
# 6. causal_attention
# ---------------------------------------------------------------------------
def test_causal_attention_matches_reference():
    q, k, v = (torch.randn(2, 4, 7, 16) for _ in range(3))
    ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    torch.testing.assert_close(M.causal_attention(q, k, v), ref, atol=1e-5, rtol=1e-5)


def test_causal_attention_ignores_the_future():
    q, k, v = (torch.randn(1, 2, 6, 8) for _ in range(3))
    out1 = M.causal_attention(q, k, v)
    k2, v2 = k.clone(), v.clone()
    k2[:, :, 4:] = torch.randn_like(k2[:, :, 4:])
    v2[:, :, 4:] = torch.randn_like(v2[:, :, 4:])
    out2 = M.causal_attention(q, k2, v2)
    torch.testing.assert_close(out1[:, :, :4], out2[:, :, :4])


def test_causal_attention_first_token_copies_its_value():
    q, k, v = (torch.randn(1, 1, 5, 8) for _ in range(3))
    torch.testing.assert_close(M.causal_attention(q, k, v)[0, 0, 0], v[0, 0, 0])


def test_causal_attention_keeps_dtype():
    q, k, v = (torch.randn(1, 2, 4, 8, dtype=torch.bfloat16) for _ in range(3))
    assert M.causal_attention(q, k, v).dtype == torch.bfloat16


# ---------------------------------------------------------------------------
# 7. swiglu_mlp
# ---------------------------------------------------------------------------
def test_swiglu_mlp_matches_definition():
    c, f = 8, 20
    x = torch.randn(2, 3, c)
    g, u, d = torch.randn(f, c), torch.randn(f, c), torch.randn(c, f)
    ref = F.linear(F.silu(F.linear(x, g)) * F.linear(x, u), d)
    torch.testing.assert_close(M.swiglu_mlp(x, g, u, d), ref)


def test_swiglu_mlp_shape():
    x = torch.randn(1, 4, 6)
    out = M.swiglu_mlp(x, torch.randn(10, 6), torch.randn(10, 6), torch.randn(6, 10))
    assert out.shape == (1, 4, 6)


# ---------------------------------------------------------------------------
# 8. attention_block
# ---------------------------------------------------------------------------
def _tiny_cfg(h=4, hkv=2, d=8):
    return M.Config(
        vocab_size=50, hidden_size=h * d, intermediate_size=64, num_hidden_layers=1,
        num_attention_heads=h, num_key_value_heads=hkv, head_dim=d, rms_norm_eps=1e-5,
        rope_theta=10000.0, max_position_embeddings=32, tie_word_embeddings=True,
    )


def _reference_attention_block(x, layer, cfg, cos, sin):
    b, t, _ = x.shape
    h, hkv, d = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
    q = F.linear(x, layer["q"]).view(b, t, h, d).transpose(1, 2)
    k = F.linear(x, layer["k"]).view(b, t, hkv, d).transpose(1, 2)
    v = F.linear(x, layer["v"]).view(b, t, hkv, d).transpose(1, 2)

    def rot(z):
        z1, z2 = z[..., : d // 2], z[..., d // 2:]
        return z * cos + torch.cat([-z2, z1], -1) * sin

    q, k = rot(q), rot(k)
    out = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
    return F.linear(out.transpose(1, 2).reshape(b, t, h * d), layer["o"])


@pytest.mark.parametrize("h,hkv", [(4, 4), (4, 2), (6, 2), (3, 1)])
def test_attention_block_matches_reference(h, hkv):
    cfg = _tiny_cfg(h=h, hkv=hkv)
    c, d = cfg.hidden_size, cfg.head_dim
    layer = {
        "q": torch.randn(h * d, c) * 0.1, "k": torch.randn(hkv * d, c) * 0.1,
        "v": torch.randn(hkv * d, c) * 0.1, "o": torch.randn(c, h * d) * 0.1,
    }
    cos, sin = M.precompute_rope(d, cfg.max_position_embeddings, cfg.rope_theta)
    x = torch.randn(2, 7, c)
    ours = M.attention_block(x, layer, cfg, cos[:7], sin[:7])
    ref = _reference_attention_block(x, layer, cfg, cos[:7], sin[:7])
    assert ours.shape == (2, 7, c)
    torch.testing.assert_close(ours, ref, atol=1e-5, rtol=1e-5)
