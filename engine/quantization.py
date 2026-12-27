"""
Stage 6, part 1: quantization maths
===================================

Store each weight matrix with fewer bits and a scale, and turn it back into
floats when it's used.

Symmetric quantization with b bits maps each weight w to an integer
    q = round(w / scale),   clamped to [-qmax, qmax]
and back with
    w_hat = q * scale
where qmax = 127 for int8 and 7 for int4, and the scale is chosen so the
largest |w| in its group maps to qmax:  scale = max|w| / qmax.

Which weights share a scale is the key design choice:
    per-channel   one scale per output row             (int8 here)
    group-wise    one scale per `group_size` weights of a row   (int4 here)

int4 values don't have their own PyTorch type, so two of them are packed into
one byte.

Functions to implement, in this order
-------------------------------------
 1. quantize_int8(w)                               Easy
 2. dequantize_int8(q, scale, dtype)               Easy
 3. quantize_int4(w, group_size)                   Medium
 4. pack_int4(q) / unpack_int4(packed)             Medium
 5. dequantize_int4(packed, scales, group_size, dtype)   Medium
 6. quantization_error(w, w_hat)                   Easy

Provided: QuantWeight, a quantized weight that works with `x @ w.T` like a
normal tensor, so the model code doesn't change.

Tests:  python -m pytest tests/test_quantization.py -v
"""

import torch

EPS = 1e-12


# ---------------------------------------------------------------------------
# 1. quantize_int8
# ---------------------------------------------------------------------------
def quantize_int8(w: torch.Tensor):
    """
    Per-channel symmetric int8: one scale per output row.

    Input   w (out, in), any float dtype
    Output  (q, scale)
            q      (out, in)  torch.int8, values in [-127, 127]
            scale  (out, 1)   torch.float32

    Steps (in float32)
        scale = max(|w|) over each row / 127      (keep the dimension: (out, 1))
        if a row is all zeros its scale is 0: replace it with EPS to avoid 0 / 0
        q = round(w / scale), clamped to [-127, 127], converted to int8

    Example
        w = [[0.5, -1.0, 0.25]]  ->  scale = [[1/127]],  q = [[64, -127, 32]]
        (0.5 * 127 = 63.5 rounds to 64; torch.round rounds halves to even, which
         gives 64 here)

    Think about it
        Why -127..127 and not -128..127? (Hint: what would the scale have to
        be for both ends to be used, and is the range then symmetric?)
    """
    w32 = w.float()

    scale = w32.abs().amax(dim = 1, keepdim = True) / 127.0

    scale = torch.where(scale == 0, torch.full_like(scale, EPS), scale)

    q = torch.round(w32 / scale).clamp(-127, 127).to(torch.int8)
    return q, scale


# ---------------------------------------------------------------------------
# 2. dequantize_int8
# ---------------------------------------------------------------------------
def dequantize_int8(q: torch.Tensor, scale: torch.Tensor, dtype=torch.float32) -> torch.Tensor:
    """
    w_hat = q * scale, returned in `dtype`.

    Inputs  q (out, in) int8;  scale (out, 1) float32
    Output  (out, in) in dtype

    Do the multiplication in float32, then convert.
    """
    return (q.float() * scale).to(dtype)


# ---------------------------------------------------------------------------
# 3. quantize_int4
# ---------------------------------------------------------------------------
def quantize_int4(w: torch.Tensor, group_size=None):
    """
    Group-wise symmetric int4: one scale per `group_size` consecutive weights
    of each row. group_size=None means one group per row (per-channel).

    Input   w (out, in)
    Output  (q, scales)
            q       (out, in)       torch.int8 holding values in [-7, 7]
            scales  (out, n_groups) torch.float32, n_groups = in / group_size

    Steps (in float32)
        1. if group_size is None: group_size = in
           raise ValueError if in is not divisible by group_size
        2. reshape w to (out, n_groups, group_size)
        3. scales = max(|w|) over the last dim / 7, with zeros replaced by EPS
        4. q = round(w / scales[..., None]) clamped to [-7, 7], int8
        5. reshape q back to (out, in)

    Think about it
        One large weight ("outlier") sets the scale for its whole group, so
        every other weight in that group gets only a few of the 15 levels.
        How does a smaller group size help?
    """
    out_f, in_f = w.shape

    if group_size is None:
        group_size = in_f
    if in_f % group_size != 0:
        raise ValueError(f"in_features {in_f} is not divisible by group_size {group_size}")

    g = w.float().reshape(out_f, in_f // group_size, group_size)

    scales = g.abs().amax(dim = -1) / 7.0
    scales = torch.where(scales == 0, torch.full_like(scales, EPS), scales)

    q = torch.round(g / scales[..., None]).clamp(-7, 7).to(torch.int8)

    return q.reshape(out_f, in_f), scales



# ---------------------------------------------------------------------------
# 4. pack_int4 / unpack_int4
# ---------------------------------------------------------------------------
def pack_int4(q: torch.Tensor) -> torch.Tensor:
    """
    Pack pairs of int4 values into single bytes.

    Input   q (out, in) int8 with values in [-8, 7], `in` even
    Output  (out, in // 2) torch.uint8

    For each pair (q[:, 2j], q[:, 2j+1]):
        lo = q[:, 2j]   + 8      (shift to 0..15)
        hi = q[:, 2j+1] + 8
        byte = lo | (hi << 4)    (lo in the low 4 bits, hi in the high 4 bits)

    Raise ValueError if `in` is odd.

    Example
        q = [[-7, 7]]  ->  lo = 1, hi = 15  ->  1 | (15 << 4) = 241  ->  [[241]]

    Hint: do the arithmetic in a wider integer type (e.g. torch.int16 or
    uint8 after the +8), since int8 can't hold 15 << 4 = 240.
    """
    if q.shape[-1] % 2!= 0:
        raise ValueError("the number of columns must be even to pack int4 pairs")

    u = (q.to(torch.int16) + 8).to(torch.uint8)
    lo = u[:,0::2]
    hi = u[:,1::2]
    return lo | (hi<<4)


def unpack_int4(packed: torch.Tensor) -> torch.Tensor:
    """
    The reverse of pack_int4.

    Input   packed (out, in // 2) uint8
    Output  (out, in) int8 with values in [-8, 7]

    For each byte: lo = byte & 0x0F, hi = byte >> 4, then subtract 8 from
    both, and interleave them back: column 2j = lo, column 2j+1 = hi.
    (torch.stack([lo, hi], dim=-1) then reshape to (out, in) does the
    interleaving.)
    """
    lo = (packed & 0x0F).to(torch.int8) - 8
    hi = (packed >> 4).to(torch.int8) - 8
    return torch.stack([lo,hi], dim = -1).reshape(packed.shape[0], -1)


# ---------------------------------------------------------------------------
# 5. dequantize_int4
# ---------------------------------------------------------------------------
def dequantize_int4(packed: torch.Tensor, scales: torch.Tensor, group_size=None, dtype=torch.float32) -> torch.Tensor:
    """
    Unpack, then multiply every group by its scale.

    Inputs  packed (out, in // 2) uint8;  scales (out, n_groups) float32
            group_size as used for quantizing (None = per-channel)
    Output  (out, in) in dtype

    Steps
        q = unpack_int4(packed)                       (out, in)
        if group_size is None: group_size = in
        reshape q to (out, n_groups, group_size), multiply by scales[..., None]
        in float32, reshape back, convert to dtype
    """
    q = unpack_int4(packed)
    out_f, in_f = q.shape

    if group_size is None:
        group_size = in_f

    w = q.float(). reshape(out_f, in_f // group_size, group_size) * scales[..., None]

    return w.reshape(out_f, in_f).to(dtype)


# ---------------------------------------------------------------------------
# 6. quantization_error
# ---------------------------------------------------------------------------
def quantization_error(w: torch.Tensor, w_hat: torch.Tensor) -> float:
    """
    Relative error  ||w - w_hat|| / ||w||  (Frobenius norm), computed in
    float32, returned as a Python float. Returns 0.0 if ||w|| is 0.

    Example
        w = [[3, 4]], w_hat = [[3, 3]]  ->  ||[0, 1]|| / ||[3, 4]|| = 1 / 5 = 0.2
    """
    w32 = w.float()
    wh32 = w_hat.float()

    denom = w32.norm()
    if denom == 0:
        return 0.0

    return float((w32 - wh32).norm() / denom)


# ---------------------------------------------------------------------------
# Provided: a quantized weight that behaves like a weight tensor in `x @ w.T`
# ---------------------------------------------------------------------------
class QuantWeight:
    """
    Holds a quantized (out, in) weight and turns it back into floats when used.

    The model code computes projections as  x @ w.T . QuantWeight supports
    exactly that: `w.T` returns a small object whose __rmatmul__ dequantizes
    the weight and multiplies. So a QuantWeight can replace a weight tensor in
    the model's layer dicts without changing any model code.

    Dequantizing on every use is the simplest correct approach, but it is NOT
    how fast quantized inference works: real kernels dequantize inside the
    matrix multiply, without ever writing the float weight to memory.
    """

    def __init__(self, w: torch.Tensor, bits: int = 8, group_size=None, dtype=None):
        if bits not in (8, 4):
            raise ValueError("bits must be 8 or 4")
        self.bits = bits
        self.group_size = group_size
        self.shape = tuple(w.shape)
        self.dtype = dtype or w.dtype
        self.device = w.device
        if bits == 8:
            self.q, self.scale = quantize_int8(w)
        else:
            q, self.scale = quantize_int4(w, group_size)
            self.q = pack_int4(q)

    def dequantize(self) -> torch.Tensor:
        if self.bits == 8:
            return dequantize_int8(self.q, self.scale, self.dtype)
        return dequantize_int4(self.q, self.scale, self.group_size, self.dtype)

    @property
    def nbytes(self) -> int:
        return self.q.numel() * self.q.element_size() + self.scale.numel() * self.scale.element_size()

    @property
    def T(self):
        return _TransposedQuantWeight(self)


class _TransposedQuantWeight:
    def __init__(self, qw: QuantWeight):
        self.qw = qw

    def __rmatmul__(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.qw.dequantize().T
