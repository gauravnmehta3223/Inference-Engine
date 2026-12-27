"""
Stage 5, part 1: the batched model
==================================

The model-side changes batching needs. The batching LOGIC (padding prompts,
generation loops, the scheduler) is in engine/batching.py; the slot cache is
in engine/kv_cache.py.

Static batching pads prompts on the LEFT, so the model must make padding
invisible: pad keys are masked out, and every sequence gets its own RoPE
positions. Continuous batching runs every slot at its own position, so a
decode step needs per-slot positions, per-slot cache writes and a per-slot
mask.

Functions to implement, in this order
-------------------------------------
 1. build_attention_mask(key_real, t_q)                        Medium
 2. masked_attention(q, k, v, allowed)                         Easy
 3. attention_block_batched(...)                               Medium
 4. BatchedModel.forward(input_ids, cache, key_real, position_ids)   Medium
 5. decode_step_slots(model, tokens, positions, cache, key_positions) Hard  (part B)

Tests:  python -m pytest tests/test_batched_model.py -v
"""

import math

import torch
import torch.nn.functional as F

from engine.cached import CachedModel
from engine.kv_cache import SlotKVCache, SlotDecodeView
from engine.model import apply_rope, repeat_kv, rms_norm, swiglu_mlp


# ---------------------------------------------------------------------------
# 1. build_attention_mask
# ---------------------------------------------------------------------------
def build_attention_mask(key_real: torch.Tensor, t_q: int) -> torch.Tensor:
    """
    Which keys may each query see? Combines the causal rule with padding.

    Inputs
        key_real  (B, t_k) bool  True where the key is a real token
        t_q       the number of queries: the LAST t_q of the t_k positions
    Output
        allowed   (B, 1, t_q, t_k) bool   (the 1 broadcasts over heads)

    Query i sits at column (t_k - t_q + i). It may see key j when
        j <= t_k - t_q + i                       (causal, as in Stage 3)
        AND (key j is real  OR  j is the query's own column)

    The "own column" exception matters for PAD queries: a pad at the start of
    a row has no real keys before it. With every key hidden, its softmax would
    be all -inf -> NaN, the NaN would flow into its K and V in the cache, and
    0 * NaN = NaN would then poison the real tokens. Letting each query see
    itself keeps everything finite. (Real queries never see pad keys: their
    own column is real.)

    Example (one row: key_real = [F, F, T, T], t_q = 4)
        query 0 (a pad):  [T, F, F, F]   <- only itself
        query 1 (a pad):  [F, T, F, F]   <- only itself
        query 2:          [F, F, T, F]
        query 3:          [F, F, T, T]
    """
    t_k = key_real.shape[-1]
    d = t_k - t_q
    ones = torch.ones(t_q, t_k, dtype = torch.bool, device=key_real.device)
    causal = ones.tril(diagonal=d)
    own = ones.tril(diagonal=d) & ones.triu(diagonal=d)
    allowed = causal[None] & (key_real[:, None,:] | own[None])
    return allowed[:,None]


# ---------------------------------------------------------------------------
# 2. masked_attention
# ---------------------------------------------------------------------------
def masked_attention(q, k, v, allowed) -> torch.Tensor:
    """
    Scaled dot-product attention with an explicit boolean mask.

    Inputs
        q        (B, H, t_q, D)
        k, v     (B, H, t_k, D)
        allowed  (B, 1, t_q, t_k) bool, True where attention is allowed
    Output
        (B, H, t_q, D), same dtype as q

    Same maths as before: scores / sqrt(D), set scores to -inf where NOT
    allowed, softmax in float32, convert back, @ v.
    """
    d = q.shape[-1]
    scores = (q @ k.transpose(-2,-1)) / math.sqrt(d)
    scores = scores.masked_fill(~allowed, float("-inf"))
    weights = torch.softmax(scores.float(), dim = -1).to(q.dtype)
    return weights @ v


# ---------------------------------------------------------------------------
# 3. attention_block_batched
# ---------------------------------------------------------------------------
def attention_block_batched(x, layer, cfg, cos, sin, cache, layer_idx, allowed):
    """
    Your Stage 3 attention_block_cached, with two changes:

      - cos, sin are (B, 1, T, D): every sequence has its OWN positions.
        Your apply_rope works unchanged: (B, 1, T, D) broadcasts against
        (B, H, T, D) just like (T, D) did.
      - attention uses masked_attention(q, k_all, v_all, allowed) instead of
        causal_attention_cached.

    Inputs
        x         (B, T, C)  normalized new tokens
        cos, sin  (B, 1, T, D)
        cache     a KVCache with batch B
        allowed   (B, 1, T, t_k) from build_attention_mask
    Output
        (B, T, C)
    """
    b, t, _ = x.shape
    h = cfg.num_attention_heads
    hkv = cfg.num_key_value_heads
    d = cfg.head_dim

    q = (x @ layer["q"].T).view(b,t,h,d).transpose(1,2)
    k = (x @ layer["k"].T).view(b,t,hkv,d).transpose(1,2)
    v = (x @ layer["v"].T).view(b,t,hkv,d).transpose(1,2)

    q = apply_rope(q, cos, sin)
    k = apply_rope(k, cos, sin)

    k_all, v_all = cache.update(layer_idx, k, v)

    n_rep = h // hkv
    out = masked_attention(q, repeat_kv(k_all,n_rep), repeat_kv(v_all,n_rep), allowed)

    out = out.transpose(1,2).reshape(b,t,h*d)
    return out @ layer["o"].T


# ---------------------------------------------------------------------------
# 4. BatchedModel
# ---------------------------------------------------------------------------
class BatchedModel(CachedModel):
    """Your CachedModel, with padding-aware attention and per-sequence positions."""

    @torch.inference_mode()
    def forward(self, input_ids, cache, key_real, position_ids, last_only: bool = True):
        """
        Inputs
            input_ids     (B, T)        new tokens (prefill: the padded prompts)
            cache         KVCache with batch B; holds cache.length earlier positions
            key_real      (B, cache.length + T) bool: True for every real key,
                          earlier AND new
            position_ids  (B, T) long: each new token's RoPE position
        Output
            (B, 1, V) if last_only, else (B, T, V)

        Steps
            1. h = embedding of input_ids
            2. cos = self.cos[position_ids].unsqueeze(1)   -> (B, 1, T, D); same for sin
               (indexing the (max_pos, D) table with a (B, T) tensor gives (B, T, D))
            3. allowed = build_attention_mask(key_real, T)
            4. the layers, with attention_block_batched
            5. cache.advance(T); last_only; final norm; logits
        """
        input_ids = input_ids.to(self.device)
        t = input_ids.shape[1]
        eps = self.cfg.rms_norm_eps

        h = F.embedding(input_ids, self.embed)

        cos = self.cos[position_ids].unsqueeze(1)
        sin = self.sin[position_ids].unsqueeze(1)

        allowed = build_attention_mask(key_real, t)

        for i, layer in enumerate(self.layers):
            h = h + attention_block_batched(rms_norm(h, layer["attn_norm"],eps), layer, self.cfg, cos, sin, cache, i, allowed)
            h = h + swiglu_mlp(rms_norm(h, layer["mlp_norm"], eps), layer["gate"], layer["up"], layer["down"])

        cache.advance(t)
        if last_only:
            h = h[:,-1:,:]

        h = rms_norm(h, self.final_norm, eps)

        return h @ self.lm_head.T

    __call__ = forward


# ---------------------------------------------------------------------------
# 5. decode_step_slots
# ---------------------------------------------------------------------------
def decode_step_slots(model: CachedModel, tokens, positions, cache: SlotKVCache, key_positions):
    """
    One decode step for every slot at once, each at its own position.

    Inputs
        tokens         (S, 1) long   each slot's newest token
        positions      (S,) long     its position (= the slot's current length)
        cache          SlotKVCache
        key_positions  (max_len,) long  torch.arange(max_len), made once
    Output
        logits (S, 1, V)

    Steps
        1. h = embedding of tokens                                   (S, 1, C)
        2. cos = model.cos[positions].view(S, 1, 1, D); same for sin
        3. allowed = (key_positions[None, :] <= positions[:, None])  (S, max_len)
           -> reshape to (S, 1, 1, max_len). Each slot sees its own history
           and its new token, nothing after.
        4. every layer:
               project q, k, v for the one new token per slot, split heads,
               RoPE with cos/sin,
               k_all, v_all = cache.write_decode(i, positions, k, v),
               repeat_kv, masked_attention(q, k_all, v_all, allowed),
               merge heads, output projection; residuals and MLP as always
        5. final norm, logits = h @ model.lm_head.T

    Free slots still compute (with position 0); their output is ignored.
    """
    s = tokens.shape[0]
    eps = model.cfg.rms_norm_eps
    d = model.cfg.head_dim

    h = F.embedding(tokens, model.embed)
    cos = model.cos[positions].view(s, 1, 1, d)
    sin = model.sin[positions].view(s, 1, 1, d)
    allowed = (key_positions[None, :] <= positions[:, None]).view(s, 1, 1, -1)

    view = SlotDecodeView(cache, positions)
    for i, layer in enumerate(model.layers):
        h = h + attention_block_batched(rms_norm(h, layer["attn_norm"], eps), layer, model.cfg, cos, sin, view, i, allowed)
        h = h + swiglu_mlp(rms_norm(h, layer["mlp_norm"], eps), layer["gate"], layer["up"], layer["down"])

    h = rms_norm(h, model.final_norm, eps)
    return h @ model.lm_head.T


