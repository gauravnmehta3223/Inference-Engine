"""
Stage 1: The Forward Pass From Scratch
======================================

Problem
-------
Implement a Llama-style transformer (the architecture of SmolLM2, Qwen2.5 and
Llama) using only basic PyTorch tensor operations, load the real weights into
it, and produce exactly the same logits as Hugging Face.

The template handles the configuration, loading the weights from
.safetensors, and organizing them per layer. You implement the maths.

Functions to implement, in this order
-------------------------------------
 1. rms_norm(x, weight, eps)                    Easy
 2. precompute_rope(head_dim, max_positions, theta)   Medium
 3. rotate_half(x)                              Easy
 4. apply_rope(x, cos, sin)                     Easy
 5. repeat_kv(x, n_rep)                         Easy
 6. causal_attention(q, k, v)                   Medium
 7. swiglu_mlp(x, w_gate, w_up, w_down)         Easy
 8. attention_block(x, layer, cfg, cos, sin)    Hard
 9. Model.forward(input_ids)                    Medium

Rules
-----
- Do NOT use torch.nn.functional.rms_norm, scaled_dot_product_attention,
  or anything from transformers inside your implementation. The tests use
  those as the reference answers.
- Allowed: tensor arithmetic, matmul (@), reshape/view/transpose,
  torch.softmax, torch.nn.functional.silu, torch.nn.functional.embedding.

Weight convention
-----------------
Every projection matrix is stored the PyTorch way: shape (out_features,
in_features). So a projection of x is  x @ W.T  (or F.linear(x, W)).

Shape names used below
----------------------
B batch, T sequence length, C hidden_size, H query heads,
Hkv key/value heads, D head_dim, V vocab_size, F intermediate_size

Run the tests (CPU is fine, no download needed except the last test):
    python -m pytest tests/test_model_units.py -v     # one function at a time
    python -m pytest tests/test_parity.py -v          # the whole model vs HF
"""

import json
import math
import os
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from safetensors.torch import load_file


# ---------------------------------------------------------------------------
# Config (provided)
# ---------------------------------------------------------------------------
@dataclass
class Config:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rms_norm_eps: float
    rope_theta: float
    max_position_embeddings: int
    tie_word_embeddings: bool

    @classmethod
    def from_json(cls, path: str) -> "Config":
        with open(path) as f:
            c = json.load(f)
        rope_theta = c.get("rope_theta")
        if rope_theta is None:
            rope_theta = (c.get("rope_parameters") or {}).get("rope_theta", 10000.0)
        return cls(
            vocab_size=c["vocab_size"],
            hidden_size=c["hidden_size"],
            intermediate_size=c["intermediate_size"],
            num_hidden_layers=c["num_hidden_layers"],
            num_attention_heads=c["num_attention_heads"],
            num_key_value_heads=c.get("num_key_value_heads", c["num_attention_heads"]),
            head_dim=c.get("head_dim") or c["hidden_size"] // c["num_attention_heads"],
            rms_norm_eps=c["rms_norm_eps"],
            rope_theta=float(rope_theta),
            max_position_embeddings=c["max_position_embeddings"],
            tie_word_embeddings=c.get("tie_word_embeddings", False),
        )


# ---------------------------------------------------------------------------
# 1. rms_norm
# ---------------------------------------------------------------------------
def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """
    Root-mean-square normalization over the LAST dimension.

        rms   = sqrt( mean(x^2) + eps )
        out   = (x / rms) * weight

    Inputs
        x       (..., C)   any dtype
        weight  (C,)       learned scale
    Output
        (..., C)  with the SAME dtype as x

    Requirements
    - Do the mean/rsqrt part in float32 (convert x with .float()), then convert
      back to x's dtype BEFORE multiplying by weight. This matches Hugging Face
      exactly; bf16 is not precise enough for the mean of squares.
    - eps goes INSIDE the square root.

    Example
        x = [[3., 4.]], weight = [1., 1.], eps = 0
        mean(x^2) = (9 + 16) / 2 = 12.5,  rms = 3.5355
        out = [[0.8485, 1.1314]]

    Think about it
        LayerNorm subtracts the mean first. RMSNorm doesn't. What does that
        save, and why do modern LLMs accept the trade-off?
    """
    x32 = x.float()
    mean_sq = x32.pow(2).mean(dim=-1, keepdim=True)
    x32 = x32 * torch.rsqrt(mean_sq + eps)
    return weight * x32.to(x.dtype)


# ---------------------------------------------------------------------------
# 2. precompute_rope
# ---------------------------------------------------------------------------
def precompute_rope(head_dim: int, max_positions: int, theta: float, device=None):
    """
    Precompute the cos and sin tables for rotary position embeddings.

    Steps
        inv_freq[i] = 1 / theta ** (2i / head_dim)     for i = 0 .. head_dim/2 - 1
        angles[p, i] = p * inv_freq[i]                 for p = 0 .. max_positions - 1
        emb = concatenate(angles, angles) along the last dim   -> (max_positions, head_dim)
        return cos(emb), sin(emb)

    Output
        cos, sin: each (max_positions, head_dim), float32, on `device`

    Requirements
    - Compute in float32.
    - The table is "half-split" (rope_interleaved = false): the first half and
      the second half of each row are identical.

    Example (head_dim = 4, theta = 100)
        inv_freq = [1, 1/10]
        cos[2] = [cos(2), cos(0.2), cos(2), cos(0.2)]

    Think about it
        Low indices i rotate fast as the position grows, high indices rotate
        slowly. Why might the model want both fast and slow "clocks"?
    """
    idx = torch.arange(0,head_dim, 2, dtype=torch.float32, device=device)
    inv_freq = 1.0 / theta ** ((idx/head_dim))

    pos = torch.arange(max_positions, dtype=torch.float32, device = device)
    angles = torch.outer(pos, inv_freq)

    emb = torch.cat([angles, angles], dim=-1)
    return emb.cos(), emb.sin()


# ---------------------------------------------------------------------------
# 3. rotate_half
# ---------------------------------------------------------------------------
def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """
    Split the last dimension into two halves [x1, x2] and return [-x2, x1].

    Example
        [1, 2, 3, 4]  ->  [-3, -4, 1, 2]

    Think about it
        Pair element j with element j + D/2. How does [-x2, x1] relate to
        rotating the 2D point (x1, x2) by 90 degrees?
    """
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat([-x2, x1], dim=-1)


# ---------------------------------------------------------------------------
# 4. apply_rope
# ---------------------------------------------------------------------------
def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """
    Rotate query or key vectors by their positions.

        out = x * cos + rotate_half(x) * sin

    Inputs
        x         (B, H, T, D)   queries or keys
        cos, sin  (T, D)         rows of the precomputed tables for these T positions
    Output
        (B, H, T, D), same dtype as x

    Requirements
    - Convert cos and sin to x's dtype first.
    - (T, D) broadcasts against (B, H, T, D) automatically.

    Think about it
        After rotation, the dot product of a query at position m and a key at
        position n depends only on m - n. The tests check this. Why is
        "relative position" a useful thing for attention to see?
    """
    cos = cos.to(x.dtype)
    sin = sin.to(x.dtype)
    return x * cos + rotate_half(x) * sin


# ---------------------------------------------------------------------------
# 5. repeat_kv
# ---------------------------------------------------------------------------
def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """
    Grouped-query attention: expand key/value heads so there is one per
    query head.

    Input   (B, Hkv, T, D)
    Output  (B, Hkv * n_rep, T, D)

    Requirements
    - Each kv head is repeated n_rep times IN A ROW:
        kv heads [a, b, c] with n_rep = 3  ->  [a, a, a, b, b, b, c, c, c]
      (not [a, b, c, a, b, c, a, b, c]). The order must match how the model
      was trained, or attention reads the wrong keys.
    - If n_rep == 1, return x unchanged.

    Think about it
        This copies data. In Stage 3, why will we store only the Hkv heads in
        the KV cache and repeat them later?
    """
    if n_rep == 1:
        return x
    return torch.repeat_interleave(x,n_rep,dim = 1)


# ---------------------------------------------------------------------------
# 6. causal_attention
# ---------------------------------------------------------------------------
def causal_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """
    Scaled dot-product attention with a causal mask.

        scores = q @ k^T / sqrt(D)                (B, H, T, T)
        scores[..., i, j] = -inf  wherever j > i  (a token can't see the future)
        weights = softmax(scores, over the last dim)
        out = weights @ v                         (B, H, T, D)

    Inputs
        q, k, v  (B, H, T, D)   (k and v already expanded with repeat_kv)
    Output
        (B, H, T, D), same dtype as q

    Requirements
    - Do the softmax in float32, then convert back to q's dtype before @ v.
    - Build the mask on the same device as q (look at torch.triu).

    Think about it
        Here q and k have the same length T. In Stage 3 a decode step has ONE
        query but T keys. Which part of this function would have to change?
    """
    d = q.shape[-1]
    t_q, t_k = q.shape[-2] , k.shape[-2]

    scores = (q @ k.transpose(-2, -1)) / math.sqrt(d)

    mask = torch.triu(torch.ones(t_q, t_k, dtype = torch.bool, device = q.device), diagonal = 1)
    scores = scores.masked_fill(mask, float("-inf"))

    weights = torch.softmax(scores.float(), dim = -1).to(q.dtype)
    return weights @ v


# ---------------------------------------------------------------------------
# 7. swiglu_mlp
# ---------------------------------------------------------------------------
def swiglu_mlp(x, w_gate, w_up, w_down) -> torch.Tensor:
    """
    The feed-forward network of each block.

        out = down( silu(gate(x)) * up(x) )

    Inputs
        x       (B, T, C)
        w_gate  (F, C)    w_up (F, C)    w_down (C, F)
    Output
        (B, T, C)

    Remember: a projection is x @ W.T.

    Think about it
        Count the FLOPs: this MLP has 3 matrices of C x F. Compare that with
        the 4 attention projections. Where does most of the model's compute go?
    """
    gate = x @ w_gate.T
    up = x @ w_up.T
    return (F.silu(gate) * up) @ w_down.T

# ---------------------------------------------------------------------------
# 8. attention_block
# ---------------------------------------------------------------------------
def attention_block(x: torch.Tensor, layer: dict, cfg: Config, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """
    The full self-attention sublayer (without the residual add and without the
    norm; the caller does both).

    Inputs
        x      (B, T, C)       already normalized
        layer  dict with "q" (H*D, C), "k" (Hkv*D, C), "v" (Hkv*D, C), "o" (C, H*D)
        cos, sin  (T, D)
    Output
        (B, T, C)

    Steps
        1. Project:  q = x @ Wq.T,  k = x @ Wk.T,  v = x @ Wv.T
        2. Split heads:  (B, T, H*D) -> (B, T, H, D) -> transpose -> (B, H, T, D)
                         (same for k and v with Hkv heads)
        3. RoPE on q and k (NOT v)
        4. repeat_kv on k and v with n_rep = H // Hkv
        5. causal_attention(q, k, v)                       -> (B, H, T, D)
        6. Merge heads:  (B, H, T, D) -> (B, T, H, D) -> (B, T, H*D)
           (after a transpose, call .contiguous() before .view, or use .reshape)
        7. Output projection:  @ Wo.T                       -> (B, T, C)

    Think about it
        Why is RoPE applied to q and k but not to v?
    """
    b, t, _ = x.shape
    h = cfg.num_attention_heads
    hkv = cfg.num_key_value_heads
    d = cfg.head_dim

    q = x @ layer["q"].T
    k = x @ layer["k"].T
    v = x @ layer["v"].T

    q = q.view(b,t,h,d).transpose(1,2)
    k = k.view(b,t,hkv,d).transpose(1,2)
    v = v.view(b,t,hkv,d).transpose(1,2)

    q = apply_rope(q, cos, sin)
    k = apply_rope(k, cos, sin)

    n_rep = h // hkv
    k = repeat_kv(k, n_rep)
    v = repeat_kv(v, n_rep)

    out = causal_attention(q,k,v)

    out = out.transpose(1,2).reshape(b,t,h*d)

    return out @layer["o"].T

# ---------------------------------------------------------------------------
# Weight loading (provided)
# ---------------------------------------------------------------------------
def load_weights(model_dir: str) -> dict:
    """Load every tensor from the model's .safetensors file(s) into a dict."""
    files = sorted(f for f in os.listdir(model_dir) if f.endswith(".safetensors"))
    if not files:
        raise FileNotFoundError(f"No .safetensors files in {model_dir}")
    weights = {}
    for name in files:
        weights.update(load_file(os.path.join(model_dir, name)))
    return weights


# ---------------------------------------------------------------------------
# 9. Model
# ---------------------------------------------------------------------------
class Model:
    def __init__(self, model_dir: str, device="cpu", dtype=torch.float32):
        """Provided: loads the config and weights and arranges them per layer."""
        self.cfg = Config.from_json(os.path.join(model_dir, "config.json"))
        self.device = torch.device(device)
        self.dtype = dtype

        raw = load_weights(model_dir)

        def w(name):
            return raw[name].to(device=self.device, dtype=dtype)

        self.embed = w("model.embed_tokens.weight")                      # (V, C)
        self.final_norm = w("model.norm.weight")                         # (C,)
        self.lm_head = w("lm_head.weight") if "lm_head.weight" in raw else self.embed   # (V, C)

        self.layers = []
        for i in range(self.cfg.num_hidden_layers):
            p = f"model.layers.{i}."
            self.layers.append({
                "attn_norm": w(p + "input_layernorm.weight"),            # (C,)
                "q": w(p + "self_attn.q_proj.weight"),                   # (H*D, C)
                "k": w(p + "self_attn.k_proj.weight"),                   # (Hkv*D, C)
                "v": w(p + "self_attn.v_proj.weight"),                   # (Hkv*D, C)
                "o": w(p + "self_attn.o_proj.weight"),                   # (C, H*D)
                "mlp_norm": w(p + "post_attention_layernorm.weight"),    # (C,)
                "gate": w(p + "mlp.gate_proj.weight"),                   # (F, C)
                "up": w(p + "mlp.up_proj.weight"),                       # (F, C)
                "down": w(p + "mlp.down_proj.weight"),                   # (C, F)
            })

        self.cos, self.sin = precompute_rope(
            self.cfg.head_dim, self.cfg.max_position_embeddings, self.cfg.rope_theta, self.device
        )

    @torch.inference_mode()
    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """
        Run the whole model.

        Input   input_ids (B, T)  token IDs (torch.long)
        Output  logits    (B, T, V)  in self.dtype

        Steps
            1. h = embedding lookup of input_ids                  (B, T, C)
               (F.embedding(input_ids, self.embed), or self.embed[input_ids])
            2. cos, sin = the first T rows of self.cos, self.sin
            3. For each layer:
                   h = h + attention_block(rms_norm(h, attn_norm), ...)
                   h = h + swiglu_mlp(rms_norm(h, mlp_norm), gate, up, down)
            4. h = rms_norm(h, self.final_norm)
            5. logits = h @ self.lm_head.T                         (B, T, V)

        Use self.cfg.rms_norm_eps for every rms_norm.

        Think about it
            The logits for EVERY position are computed, but generation only
            needs the last one. How much work could you skip in step 5?
        """
        input_ids = input_ids.to(self.device)
        t = input_ids.shape[1]
        eps = self.cfg.rms_norm_eps

        h = F.embedding(input_ids, self.embed)

        cos, sin = self.cos[:t] , self.sin[:t]

        for layer in self.layers:
            h = h + attention_block(rms_norm(h,layer["attn_norm"],eps), layer, self.cfg,cos,sin)
            h = h + swiglu_mlp(rms_norm(h,layer["mlp_norm"],eps), layer["gate"], layer["up"], layer["down"])

        h = rms_norm(h, self.final_norm, eps)

        return h @ self.lm_head.T

    __call__ = forward
