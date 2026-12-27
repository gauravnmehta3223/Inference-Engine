"""
Stage 6 tests for engine/quantization.py. CPU only.

    python -m pytest tests/test_quantization.py -v
    python -m pytest tests/test_quantization.py -v -k int8        # one group
"""

import pytest
import torch

from engine import quantization as Q

torch.manual_seed(0)


# ---------------------------------------------------------------------------
# 1-2. int8
# ---------------------------------------------------------------------------
def test_int8_example():
    q, scale = Q.quantize_int8(torch.tensor([[0.5, -1.0, 0.25]]))
    assert q.dtype == torch.int8 and scale.dtype == torch.float32
    assert scale.shape == (1, 1)
    torch.testing.assert_close(scale, torch.tensor([[1 / 127]]))
    assert q.tolist() == [[64, -127, 32]]


def test_int8_per_row_scales_and_range():
    w = torch.randn(6, 32) * torch.arange(1, 7).float()[:, None]
    q, scale = Q.quantize_int8(w)
    assert scale.shape == (6, 1)
    torch.testing.assert_close(scale[:, 0], w.abs().amax(1) / 127)
    assert int(q.abs().max()) == 127
    assert q.abs().amax(1).tolist() == [127] * 6, "every row's largest weight maps to ±127"


def test_int8_roundtrip_error_small():
    w = torch.randn(64, 128)
    q, scale = Q.quantize_int8(w)
    w_hat = Q.dequantize_int8(q, scale)
    assert (w - w_hat).abs().max() <= scale.max() / 2 + 1e-6, "error is at most half a step"
    assert Q.quantization_error(w, w_hat) < 0.01


def test_int8_zero_row_is_safe():
    w = torch.zeros(2, 4)
    w[1] = torch.tensor([1.0, -2.0, 0.5, 0.0])
    q, scale = Q.quantize_int8(w)
    w_hat = Q.dequantize_int8(q, scale)
    assert torch.isfinite(w_hat).all()
    assert q[0].tolist() == [0, 0, 0, 0]


def test_int8_dequantize_dtype_and_bf16_input():
    w = torch.randn(4, 8).bfloat16()
    q, scale = Q.quantize_int8(w)
    assert Q.dequantize_int8(q, scale, torch.bfloat16).dtype == torch.bfloat16


# ---------------------------------------------------------------------------
# 3. int4
# ---------------------------------------------------------------------------
def test_int4_range_and_shapes():
    w = torch.randn(8, 64)
    q, scales = Q.quantize_int4(w, group_size=16)
    assert q.dtype == torch.int8 and q.shape == (8, 64)
    assert scales.shape == (8, 4) and scales.dtype == torch.float32
    assert int(q.min()) >= -7 and int(q.max()) <= 7


def test_int4_group_scales():
    w = torch.randn(3, 32)
    _, scales = Q.quantize_int4(w, group_size=8)
    expected = w.reshape(3, 4, 8).abs().amax(-1) / 7
    torch.testing.assert_close(scales, expected)


def test_int4_per_channel_when_group_none():
    w = torch.randn(5, 24)
    _, scales = Q.quantize_int4(w, group_size=None)
    assert scales.shape == (5, 1)


def test_int4_rejects_bad_group():
    with pytest.raises(ValueError):
        Q.quantize_int4(torch.randn(2, 10), group_size=4)


# ---------------------------------------------------------------------------
# 4. pack / unpack
# ---------------------------------------------------------------------------
def test_pack_example():
    packed = Q.pack_int4(torch.tensor([[-7, 7]], dtype=torch.int8))
    assert packed.dtype == torch.uint8
    assert packed.tolist() == [[241]]


def test_pack_unpack_roundtrip():
    q = torch.randint(-8, 8, (5, 12), dtype=torch.int8)
    packed = Q.pack_int4(q)
    assert packed.shape == (5, 6)
    out = Q.unpack_int4(packed)
    assert out.dtype == torch.int8
    assert torch.equal(out, q)


def test_pack_halves_memory():
    q = torch.zeros(16, 64, dtype=torch.int8)
    packed = Q.pack_int4(q)
    assert packed.numel() * packed.element_size() == q.numel() * q.element_size() // 2


def test_pack_rejects_odd():
    with pytest.raises(ValueError):
        Q.pack_int4(torch.zeros(2, 3, dtype=torch.int8))


# ---------------------------------------------------------------------------
# 5. dequantize_int4
# ---------------------------------------------------------------------------
def test_int4_roundtrip():
    w = torch.randn(16, 64)
    q, scales = Q.quantize_int4(w, group_size=16)
    w_hat = Q.dequantize_int4(Q.pack_int4(q), scales, group_size=16)
    assert w_hat.shape == w.shape and w_hat.dtype == torch.float32
    step = scales.repeat_interleave(16, dim=1)
    assert ((w - w_hat).abs() <= step / 2 + 1e-6).all(), "error is at most half a step in each group"


def test_int4_dequantize_dtype_and_per_channel():
    w = torch.randn(4, 16)
    q, scales = Q.quantize_int4(w)
    out = Q.dequantize_int4(Q.pack_int4(q), scales, None, torch.bfloat16)
    assert out.dtype == torch.bfloat16 and out.shape == (4, 16)


def test_groups_beat_per_channel_with_outliers():
    w = torch.randn(32, 256)
    w[:, 0] *= 50                                      # one outlier column
    def err(g):
        q, s = Q.quantize_int4(w, g)
        return Q.quantization_error(w, Q.dequantize_int4(Q.pack_int4(q), s, g))
    assert err(32) < err(None) / 2


# ---------------------------------------------------------------------------
# 6. quantization_error
# ---------------------------------------------------------------------------
def test_quantization_error_example():
    assert Q.quantization_error(torch.tensor([[3.0, 4.0]]), torch.tensor([[3.0, 3.0]])) == pytest.approx(0.2)
    assert Q.quantization_error(torch.zeros(2, 2), torch.zeros(2, 2)) == 0.0
    assert isinstance(Q.quantization_error(torch.ones(2), torch.ones(2)), float)


# ---------------------------------------------------------------------------
# Provided QuantWeight (uses your functions)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("bits,group", [(8, None), (4, None), (4, 16)])
def test_quant_weight_matmul(bits, group):
    w = torch.randn(24, 64)
    qw = Q.QuantWeight(w, bits=bits, group_size=group)
    x = torch.randn(2, 5, 64)
    torch.testing.assert_close(x @ qw.T, x @ qw.dequantize().T)
    assert (x @ qw.T).shape == (2, 5, 24)
    assert qw.nbytes < w.numel() * w.element_size()
