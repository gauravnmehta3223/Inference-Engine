"""
Stage 3: The KV Cache
=====================

Problem
-------
The naive loop recomputes the keys and values of every earlier token at
every step, even though they never change. Store them once, in a KV cache,
so that after the prompt has been processed (prefill), each decode step
sends only the ONE newest token through the model.

This file reuses your Stage 1 functions (rms_norm, apply_rope, repeat_kv,
swiglu_mlp) and your Stage 2 greedy_next_token. You don't change model.py.

Functions to implement, in this order
-------------------------------------
 1. kv_cache_bytes(cfg, batch, seq_len, dtype_bytes)         Easy
 2. KVCache.__init__ / update / advance / reset             Medium
 3. causal_attention_cached(q, k, v)                         Medium
 4. attention_block_cached(x, layer, cfg, cos, sin, cache, layer_idx)   Hard
 5. CachedModel.forward(input_ids, cache, last_only=True)    Medium
 6. generate_cached(model, input_ids, max_new_tokens, ...)   Medium

Provided: ConcatKVCache (a cache that grows with torch.cat, for comparison),
CachedModel.new_cache.

Run the tests (CPU is fine; the last test uses models/SmolLM2-135M if present):
    python -m pytest tests/test_cached.py -v

Run the experiment on your GPU:
    python -m benchmarks.stage3_kv_cache
"""

import math
import time

import torch

from engine.generate import greedy_next_token
from engine.kv_cache import ConcatKVCache, KVCache, kv_cache_bytes  # noqa: F401
from engine.model import Config, Model, apply_rope, repeat_kv, rms_norm, swiglu_mlp

# ---------------------------------------------------------------------------
# 3. causal_attention_cached
# ---------------------------------------------------------------------------
def causal_attention_cached(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """
    Causal attention where the queries are the LAST t_q positions of the
    t_k positions that the keys cover.

    Inputs
        q     (B, H, t_q, D)   the new tokens
        k, v  (B, H, t_k, D)   every token so far (cached + new), t_k >= t_q
    Output
        (B, H, t_q, D), same dtype as q

    Query row i sits at absolute position (t_k - t_q + i), so it may see keys
    0 .. t_k - t_q + i, and must not see the ones after.

    Requirements
    - Same maths as Stage 1: scores / sqrt(D), mask with -inf, softmax in
      float32, convert back, @ v.
    - The mask is torch.triu(ones(t_q, t_k), diagonal = t_k - t_q + 1).
    - When t_q == 1 the new token may see everything: skip building the mask.
    - When t_q == t_k this must give exactly the Stage 1 result.

    Example (t_q = 2, t_k = 4): allowed keys
        query 0 (position 2): keys 0, 1, 2
        query 1 (position 3): keys 0, 1, 2, 3
    """
    d = q.shape[-1]
    t_q, t_k = q.shape[2], k.shape[2]

    scores = (q @ k.transpose(-2, -1)) / math.sqrt(d)

    if t_q > 1:
        mask = torch.triu(torch.ones(t_q, t_k, dtype = torch.bool,device = q.device),diagonal = t_k - t_q + 1)
        scores = scores.masked_fill(mask,float("-inf"))

    weights = torch.softmax(scores.float(),dim = -1).to(q.dtype)

    return weights @ v


# ---------------------------------------------------------------------------
# 4. attention_block_cached
# ---------------------------------------------------------------------------
def attention_block_cached(x, layer: dict, cfg: Config, cos, sin, cache, layer_idx: int):
    """
    The Stage 1 attention block, with a KV cache.

    Inputs
        x          (B, T, C)  normalized hidden states of the T NEW tokens only
        layer      the layer's weights ("q", "k", "v", "o")
        cos, sin   (T, D)     table rows for the new tokens' REAL positions
                              (cache.length .. cache.length + T - 1); the
                              caller slices them
        cache      a KVCache (or ConcatKVCache)
        layer_idx  which layer this is
    Output
        (B, T, C)

    Steps (compare with your Stage 1 attention_block)
        1. Project and split heads exactly as before    q (B,H,T,D), k/v (B,Hkv,T,D)
        2. RoPE on q and k with the given cos, sin
        3. k_all, v_all = cache.update(layer_idx, k, v)  (Hkv heads, BEFORE repeat)
        4. repeat_kv on k_all and v_all
        5. causal_attention_cached(q, k_all, v_all)
        6. Merge heads and apply the output projection exactly as before

    Think about it
        In a decode step (T = 1), which tensors in this function have a size
        that grows with the context length, and which stay the same?
    """
    b,t,c = x.shape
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
    k_all = repeat_kv(k_all, n_rep)
    v_all = repeat_kv(v_all, n_rep)

    out = causal_attention_cached(q, k_all, v_all)

    out = out.transpose(1,2).reshape(b,t,h*d)
    return out @ layer["o"].T

# ---------------------------------------------------------------------------
# 5. CachedModel
# ---------------------------------------------------------------------------
class CachedModel(Model):
    """Your Stage 1 Model (same weight loading), with a cache-aware forward."""

    def new_cache(self, batch: int, max_len: int, kind: str = "static"):
        """Provided. kind = "static" (your KVCache) or "concat" (ConcatKVCache)."""
        cls = {"static": KVCache, "concat": ConcatKVCache}[kind]
        return cls(
            self.cfg.num_hidden_layers, batch, self.cfg.num_key_value_heads, max_len,
            self.cfg.head_dim, device=self.device, dtype=self.dtype,
        )

    @torch.inference_mode()
    def forward(self, input_ids: torch.Tensor, cache, last_only: bool = True) -> torch.Tensor:
        """
        Process the NEW tokens input_ids, using and extending the cache.

        Inputs
            input_ids  (B, T)  prefill: the whole prompt; decode: (B, 1)
            cache      holds the earlier positions; cache.length of them
            last_only  if True, compute logits only for the last position
        Output
            (B, 1, V) if last_only, else (B, T, V)

        Steps
            1. start = cache.length; raise ValueError if start + T is larger
               than self.cfg.max_position_embeddings
            2. h = embedding lookup
            3. cos, sin = rows start .. start + T - 1 of self.cos, self.sin
            4. 30 layers, exactly like Stage 1 but with attention_block_cached
               (pass the cache and the layer index)
            5. cache.advance(T)        (once, after all layers)
            6. if last_only: keep only h[:, -1:, :]
            7. final rms_norm, then logits = h @ self.lm_head.T

        Think about it
            Step 6 comes BEFORE the final norm and the logits. How much of the
            biggest matrix multiply does that skip for a 1,000-token prompt?
        """
        input_ids = input_ids.to(self.device)
        t = input_ids.shape[1]
        start = cache.length

        if start + t > self.cfg.max_position_embeddings:
            raise ValueError(
                f"sequence of {start + t} tokens is longer than max_position_embeddings "
                f"({self.cfg.max_position_embeddings})"
            )

        eps = self.cfg.rms_norm_eps

        h = torch.nn.functional.embedding(input_ids, self.embed)

        cos = self.cos[start:start + t]
        sin = self.sin[start:start + t]

        for i, layer in enumerate(self.layers):
            h = h + attention_block_cached(rms_norm(h, layer["attn_norm"],eps), layer, self.cfg, cos, sin, cache, i)
            h = h + swiglu_mlp(rms_norm(h, layer["mlp_norm"], eps),layer["gate"],layer["up"], layer["down"])

        cache.advance(t)

        if last_only:
            h = h[:, -1:, :]

        h = rms_norm(h, self.final_norm, eps)
        return h @ self.lm_head.T

    __call__ = forward   # needed: the parent's __call__ points at the parent's forward


# ---------------------------------------------------------------------------
# 6. generate_cached
# ---------------------------------------------------------------------------
def generate_cached(model: CachedModel, input_ids: torch.Tensor, max_new_tokens: int,
                    eos_token_id=None, step_times=None, cache_kind: str = "static") -> torch.Tensor:
    """
    Greedy generation with a KV cache. Same inputs and output as
    generate_naive, plus cache_kind ("static" or "concat").

    Steps
        cache = model.new_cache(B, T + max_new_tokens, kind=cache_kind)
        step 1 (prefill): logits = model.forward(input_ids, cache)
        every later step (decode): logits = model.forward(<only the newest token>, cache)
        pick with greedy_next_token, append to the output, stop on eos like Stage 2

    Requirements
    - The output must be IDENTICAL to generate_naive (the tests check this).
    - step_times: one entry per generated token, timed exactly like Stage 2.
      step_times[0] is the prefill (it becomes TTFT); the rest are decode steps.
    - max_new_tokens = 0 returns the prompt unchanged.
    - Call model.forward(...) explicitly.

    Think about it
        Why is the cache sized T + max_new_tokens, and not larger?
    """
    b , t = input_ids.shape
    ids = input_ids
    if max_new_tokens == 0:
        return ids

    cache = model.new_cache(b, t + max_new_tokens, kind= cache_kind)
    next_input = input_ids

    with torch.inference_mode():
        for _ in range(max_new_tokens):
            if step_times is not None:
                if ids.is_cuda:
                    torch.cuda.synchronize()
                start = time.perf_counter()

            logits = model.forward(next_input, cache)
            next_id = greedy_next_token(logits)
            ids = torch.cat([ids, next_id], dim = 1)
            next_input = next_id

            if step_times is not None:
                if ids.is_cuda:
                    torch.cuda.synchronize()
                step_times.append(time.perf_counter()- start)

            if eos_token_id is not None and bool((next_id == eos_token_id).all()):
                break

    return ids
