"""
Stage 3 tests. CPU only; the last test uses models/SmolLM2-135M if present.

    python -m pytest tests/test_cached.py -v
    python -m pytest tests/test_cached.py -v -k kv_cache_bytes      # one function
"""

import math
import os

import pytest
import torch
import torch.nn.functional as F

from engine import cached as C
from engine.generate import generate_naive
from engine.model import Config

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _cfg(layers=30, kv=3, d=64, heads=9):
    return Config(
        vocab_size=100, hidden_size=heads * d, intermediate_size=64, num_hidden_layers=layers,
        num_attention_heads=heads, num_key_value_heads=kv, head_dim=d, rms_norm_eps=1e-5,
        rope_theta=10000.0, max_position_embeddings=8192, tie_word_embeddings=True,
    )


# ---------------------------------------------------------------------------
# 1. kv_cache_bytes
# ---------------------------------------------------------------------------
def test_kv_cache_bytes_smollm2():
    assert C.kv_cache_bytes(_cfg(30, 3, 64, 9), batch=1, seq_len=1) == 23040


def test_kv_cache_bytes_qwen():
    assert C.kv_cache_bytes(_cfg(24, 2, 64, 14), batch=1, seq_len=1) == 12288


def test_kv_cache_bytes_scales():
    cfg = _cfg()
    one = C.kv_cache_bytes(cfg, 1, 1)
    assert C.kv_cache_bytes(cfg, 4, 1000) == one * 4 * 1000
    assert C.kv_cache_bytes(cfg, 1, 10, dtype_bytes=4) == one * 10 * 2
    assert isinstance(C.kv_cache_bytes(cfg, 2, 3), int)


# ---------------------------------------------------------------------------
# 2. KVCache
# ---------------------------------------------------------------------------
def _cache(max_len=10, layers=2, batch=1, kv=2, d=4):
    return C.KVCache(layers, batch, kv, max_len, d)


def test_kvcache_allocates_once():
    c = _cache(max_len=10, layers=3, batch=2, kv=2, d=4)
    assert c.k.shape == (3, 2, 2, 10, 4) and c.v.shape == (3, 2, 2, 10, 4)
    assert c.length == 0 and c.max_len == 10
    assert c.k.dtype == torch.float32


def test_kvcache_update_returns_everything_so_far():
    c = _cache()
    k1, v1 = torch.randn(1, 2, 3, 4), torch.randn(1, 2, 3, 4)
    ka, va = c.update(0, k1, v1)
    assert ka.shape == (1, 2, 3, 4)
    torch.testing.assert_close(ka, k1)
    torch.testing.assert_close(va, v1)
    c.advance(3)

    k2, v2 = torch.randn(1, 2, 1, 4), torch.randn(1, 2, 1, 4)
    ka, va = c.update(0, k2, v2)
    assert ka.shape == (1, 2, 4, 4)
    torch.testing.assert_close(ka, torch.cat([k1, k2], dim=2))
    torch.testing.assert_close(va, torch.cat([v1, v2], dim=2))


def test_kvcache_update_does_not_advance():
    c = _cache()
    c.update(0, torch.randn(1, 2, 3, 4), torch.randn(1, 2, 3, 4))
    c.update(1, torch.randn(1, 2, 3, 4), torch.randn(1, 2, 3, 4))
    assert c.length == 0
    c.advance(3)
    assert c.length == 3


def test_kvcache_layers_are_independent():
    c = _cache()
    a, b = torch.ones(1, 2, 2, 4), torch.full((1, 2, 2, 4), 2.0)
    c.update(0, a, a)
    kb, _ = c.update(1, b, b)
    ka, _ = c.update(0, a, a)
    torch.testing.assert_close(ka, a)
    torch.testing.assert_close(kb, b)


def test_kvcache_writes_in_place():
    c = _cache()
    k_before = c.k
    c.update(0, torch.randn(1, 2, 2, 4), torch.randn(1, 2, 2, 4))
    assert c.k is k_before, "update must write into the preallocated tensor, not replace it"
    ka, _ = c.update(0, torch.randn(1, 2, 2, 4), torch.randn(1, 2, 2, 4))
    assert ka.data_ptr() == c.k[0].data_ptr(), "update should return a view, not a copy"


def test_kvcache_overflow():
    c = _cache(max_len=4)
    c.update(0, torch.randn(1, 2, 3, 4), torch.randn(1, 2, 3, 4))
    c.advance(3)
    with pytest.raises(ValueError):
        c.update(0, torch.randn(1, 2, 2, 4), torch.randn(1, 2, 2, 4))
    with pytest.raises(ValueError):
        c.advance(2)


def test_kvcache_reset():
    c = _cache()
    c.update(0, torch.randn(1, 2, 3, 4), torch.randn(1, 2, 3, 4))
    c.advance(3)
    c.reset()
    assert c.length == 0
    new = torch.randn(1, 2, 2, 4)
    ka, _ = c.update(0, new, new)
    torch.testing.assert_close(ka, new)


# ---------------------------------------------------------------------------
# 3. causal_attention_cached
# ---------------------------------------------------------------------------
def _reference(q, k, v):
    t_q, t_k = q.shape[-2], k.shape[-2]
    allowed = torch.ones(t_q, t_k, dtype=torch.bool).tril(diagonal=t_k - t_q)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=allowed)


def test_cached_attention_square_equals_causal():
    q, k, v = (torch.randn(2, 3, 6, 8) for _ in range(3))
    ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    torch.testing.assert_close(C.causal_attention_cached(q, k, v), ref, atol=1e-5, rtol=1e-5)


def test_cached_attention_single_query_sees_everything():
    q = torch.randn(1, 2, 1, 8)
    k, v = torch.randn(1, 2, 7, 8), torch.randn(1, 2, 7, 8)
    ref = F.scaled_dot_product_attention(q, k, v)        # no mask at all
    torch.testing.assert_close(C.causal_attention_cached(q, k, v), ref, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("t_q,t_k", [(2, 4), (3, 7), (5, 5), (1, 9)])
def test_cached_attention_offset_mask(t_q, t_k):
    q = torch.randn(1, 2, t_q, 8)
    k, v = torch.randn(1, 2, t_k, 8), torch.randn(1, 2, t_k, 8)
    torch.testing.assert_close(C.causal_attention_cached(q, k, v), _reference(q, k, v), atol=1e-5, rtol=1e-5)


def test_cached_attention_equals_last_rows_of_full():
    q, k, v = (torch.randn(1, 2, 7, 8) for _ in range(3))
    full = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    torch.testing.assert_close(C.causal_attention_cached(q[:, :, -3:], k, v), full[:, :, -3:], atol=1e-5, rtol=1e-5)


def test_cached_attention_keeps_dtype():
    q, k, v = (torch.randn(1, 2, 3, 8, dtype=torch.bfloat16) for _ in range(3))
    assert C.causal_attention_cached(q[:, :, -1:], k, v).dtype == torch.bfloat16


# ---------------------------------------------------------------------------
# 4-6. the model and generation, against your Stage 1 and Stage 2 code
# ---------------------------------------------------------------------------
transformers = pytest.importorskip("transformers")
from transformers import LlamaConfig, LlamaForCausalLM  # noqa: E402

from engine.model import Model  # noqa: E402


@pytest.fixture(scope="module")
def tiny_dir(tmp_path_factory):
    torch.manual_seed(0)
    cfg = LlamaConfig(
        vocab_size=128, hidden_size=64, intermediate_size=160, num_hidden_layers=3,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=128,
        tie_word_embeddings=True,
    )
    path = tmp_path_factory.mktemp("tiny")
    LlamaForCausalLM(cfg).eval().save_pretrained(path)
    return str(path)


@pytest.fixture(scope="module")
def models(tiny_dir):
    return Model(tiny_dir, device=DEVICE), C.CachedModel(tiny_dir, device=DEVICE)


def test_attention_block_cached_prefill_matches_stage1(models):
    from engine.model import attention_block

    base, cm = models
    layer, cfg = cm.layers[0], cm.cfg
    x = torch.randn(2, 6, cfg.hidden_size, device=DEVICE)
    cache = cm.new_cache(2, 20)
    ours = C.attention_block_cached(x, layer, cfg, cm.cos[:6], cm.sin[:6], cache, 0)
    ref = attention_block(x, layer, cfg, cm.cos[:6], cm.sin[:6])
    torch.testing.assert_close(ours, ref, atol=1e-5, rtol=1e-5)
    assert cache.length == 0, "attention_block_cached must not advance the cache"


@pytest.mark.parametrize("kind", ["static", "concat"])
def test_prefill_logits_match_stage1(models, kind):
    base, cm = models
    ids = torch.randint(0, 128, (2, 9), device=DEVICE)
    cache = cm.new_cache(2, 32, kind=kind)
    out = cm.forward(ids, cache, last_only=False)
    torch.testing.assert_close(out, base(ids), atol=1e-4, rtol=1e-4)
    assert cache.length == 9


def test_last_only_shape_and_value(models):
    base, cm = models
    ids = torch.randint(0, 128, (1, 7), device=DEVICE)
    out = cm.forward(ids, cm.new_cache(1, 16))
    assert out.shape == (1, 1, 128)
    torch.testing.assert_close(out[:, 0], base(ids)[:, -1], atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("kind", ["static", "concat"])
def test_incremental_decode_matches_full_forward(models, kind):
    base, cm = models
    seq = torch.randint(0, 128, (2, 15), device=DEVICE)
    cache = cm.new_cache(2, 15, kind=kind)
    cm.forward(seq[:, :5], cache)                                  # prefill 5
    for t in range(5, 15):                                          # then one token at a time
        step = cm.forward(seq[:, t:t + 1], cache)[:, 0]
        full = base(seq[:, : t + 1])[:, -1]
        torch.testing.assert_close(step, full, atol=1e-4, rtol=1e-4, msg=f"mismatch at position {t}")
    assert cache.length == 15


def test_forward_rejects_too_long(models):
    _, cm = models
    cache = cm.new_cache(1, 200)
    with pytest.raises(ValueError):
        cm.forward(torch.zeros(1, cm.cfg.max_position_embeddings + 1, dtype=torch.long, device=DEVICE), cache)


@pytest.mark.parametrize("kind", ["static", "concat"])
def test_generate_cached_matches_naive(models, kind):
    base, cm = models
    ids = torch.randint(0, 128, (2, 6), device=DEVICE)
    assert torch.equal(C.generate_cached(cm, ids, 20, cache_kind=kind), generate_naive(base, ids, 20))


def test_generate_cached_step_times_and_zero(models):
    _, cm = models
    ids = torch.randint(0, 128, (1, 4), device=DEVICE)
    times = []
    out = C.generate_cached(cm, ids, 7, step_times=times)
    assert out.shape == (1, 11) and len(times) == 7
    assert torch.equal(C.generate_cached(cm, ids, 0), ids)


def test_generate_cached_eos(models):
    _, cm = models
    ids = torch.randint(0, 128, (1, 4), device=DEVICE)
    full = C.generate_cached(cm, ids, 20)
    eos = int(full[0, 4 + 2])                     # the 3rd generated token
    stopped = C.generate_cached(cm, ids, 20, eos_token_id=eos)
    first = (full[0, 4:] == eos).nonzero()[0].item()
    assert stopped.shape[1] == 4 + first + 1


def test_generate_cached_does_not_modify_input(models):
    _, cm = models
    ids = torch.randint(0, 128, (1, 4), device=DEVICE)
    before = ids.clone()
    C.generate_cached(cm, ids, 5)
    assert torch.equal(ids, before)


SMOLLM_DIR = os.path.join("models", "SmolLM2-135M")


@pytest.mark.skipif(not os.path.isdir(SMOLLM_DIR), reason=f"{SMOLLM_DIR} not found")
def test_smollm2_cached_matches_naive():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(SMOLLM_DIR)
    ids = tok(["The history of computing began with mechanical calculators, and"], return_tensors="pt")["input_ids"].to(DEVICE)
    naive = generate_naive(Model(SMOLLM_DIR, device=DEVICE, dtype=torch.float32), ids, 30)
    cached = C.generate_cached(C.CachedModel(SMOLLM_DIR, device=DEVICE, dtype=torch.float32), ids, 30)
    print("\n  cached:", repr(tok.decode(cached[0], skip_special_tokens=True)))
    assert torch.equal(cached, naive)
