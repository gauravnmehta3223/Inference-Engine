"""
Stage 5 tests for engine/batched_model.py. CPU only.

    python -m pytest tests/test_batched_model.py -v
"""

import pytest
import torch
import torch.nn.functional as F

from engine import batched_model as BM
from engine.kv_cache import SlotKVCache

T_, F_ = True, False


# ---------------------------------------------------------------------------
# 1. build_attention_mask
# ---------------------------------------------------------------------------
def test_mask_example_from_docstring():
    allowed = BM.build_attention_mask(torch.tensor([[F_, F_, T_, T_]]), 4)
    assert allowed.shape == (1, 1, 4, 4)
    assert allowed[0, 0].tolist() == [
        [T_, F_, F_, F_],
        [F_, T_, F_, F_],
        [F_, F_, T_, F_],
        [F_, F_, T_, T_],
    ]


def test_mask_no_padding_is_causal():
    allowed = BM.build_attention_mask(torch.ones(2, 5, dtype=torch.bool), 5)
    expected = torch.ones(5, 5, dtype=torch.bool).tril()
    assert torch.equal(allowed[0, 0], expected) and torch.equal(allowed[1, 0], expected)


def test_mask_decode_step():
    key_real = torch.tensor([[F_, T_, T_, T_], [T_, T_, T_, T_]])
    allowed = BM.build_attention_mask(key_real, 1)
    assert allowed.shape == (2, 1, 1, 4)
    assert allowed[:, 0, 0].tolist() == [[F_, T_, T_, T_], [T_, T_, T_, T_]]


def test_mask_every_query_sees_something():
    key_real = torch.tensor([[F_, F_, F_, T_, T_], [T_, T_, T_, T_, T_]])
    allowed = BM.build_attention_mask(key_real, 5)
    assert allowed.any(dim=-1).all()


# ---------------------------------------------------------------------------
# 2. masked_attention
# ---------------------------------------------------------------------------
def test_masked_attention_matches_reference():
    q, k, v = (torch.randn(2, 3, 4, 8) for _ in range(3))
    allowed = BM.build_attention_mask(torch.tensor([[F_, T_, T_, T_], [T_, T_, T_, T_]]), 4)
    ref = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed)
    torch.testing.assert_close(BM.masked_attention(q, k, v, allowed), ref, atol=1e-5, rtol=1e-5)


def test_masked_attention_finite_with_padding():
    q, k, v = (torch.randn(1, 2, 5, 8) for _ in range(3))
    allowed = BM.build_attention_mask(torch.tensor([[F_, F_, F_, T_, T_]]), 5)
    assert torch.isfinite(BM.masked_attention(q, k, v, allowed)).all()


def test_masked_attention_keeps_dtype():
    q, k, v = (torch.randn(1, 2, 3, 8, dtype=torch.bfloat16) for _ in range(3))
    allowed = torch.ones(1, 1, 3, 3, dtype=torch.bool)
    assert BM.masked_attention(q, k, v, allowed).dtype == torch.bfloat16


# ---------------------------------------------------------------------------
# 3-5. on a tiny model
# ---------------------------------------------------------------------------
pytest.importorskip("transformers")
from transformers import LlamaConfig, LlamaForCausalLM  # noqa: E402

from engine.cached import CachedModel  # noqa: E402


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
def bm(tiny_dir):
    return BM.BatchedModel(tiny_dir)


@pytest.fixture(scope="module")
def cm(tiny_dir):
    return CachedModel(tiny_dir)


def _prompts(seed, lengths):
    g = torch.Generator().manual_seed(seed)
    return [torch.randint(1, 128, (n,), generator=g).tolist() for n in lengths]


def _alone(cm, prompt, n):
    out = generate_cached(cm, torch.tensor([prompt]), n)
    return out[0, len(prompt):].tolist()


def test_attention_block_batched_without_padding_matches_cached(bm):
    from engine.cached import attention_block_cached

    cfg = bm.cfg
    x = torch.randn(2, 5, cfg.hidden_size)
    c1, c2 = bm.new_cache(2, 10), bm.new_cache(2, 10)
    pos = torch.arange(5).expand(2, 5)
    allowed = BM.build_attention_mask(torch.ones(2, 5, dtype=torch.bool), 5)
    ours = BM.attention_block_batched(x, bm.layers[0], cfg, bm.cos[pos].unsqueeze(1), bm.sin[pos].unsqueeze(1), c1, 0, allowed)
    ref = attention_block_cached(x, bm.layers[0], cfg, bm.cos[:5], bm.sin[:5], c2, 0)
    torch.testing.assert_close(ours, ref, atol=1e-5, rtol=1e-5)


def test_batched_prefill_matches_each_prompt_alone(bm, cm):
    prompts = _prompts(1, [7, 3, 5])
    ids = torch.zeros(3, 7, dtype=torch.long)
    mask = torch.zeros(3, 7, dtype=torch.bool)
    for i, p in enumerate(prompts):                        # left padding, built by hand
        ids[i, 7 - len(p):] = torch.tensor(p)
        mask[i, 7 - len(p):] = True
    pos = (mask.long().cumsum(-1) - 1).clamp(min=0)
    cache = bm.new_cache(3, 10)
    logits = bm.forward(ids, cache, mask, pos)
    assert logits.shape == (3, 1, 128) and cache.length == 7
    for i, p in enumerate(prompts):
        alone = cm.forward(torch.tensor([p]), cm.new_cache(1, len(p)))
        torch.testing.assert_close(logits[i], alone[0], atol=1e-4, rtol=1e-4, msg=f"prompt {i}")


def test_decode_step_slots_matches_cached(cm):
    prompts = _prompts(6, [5, 2, 7])
    cfg = cm.cfg
    cache = SlotKVCache(cfg.num_hidden_layers, 3, cfg.num_key_value_heads, 16, cfg.head_dim)
    refs, last = [], []
    for s, p in enumerate(prompts):
        c = cm.new_cache(1, len(p) + 1)
        logits = cm.forward(torch.tensor([p]), c)
        cache.write_prompt(s, c.k[:, 0, :, :len(p)], c.v[:, 0, :, :len(p)])
        tok = logits[0, -1].argmax().item()
        last.append(tok)
        refs.append(cm.forward(torch.tensor([[tok]]), c)[0])
    out = BM.decode_step_slots(cm, torch.tensor(last)[:, None], cache.lengths.clone(), cache, torch.arange(16))
    assert out.shape == (3, 1, 128)
    for s in range(3):
        torch.testing.assert_close(out[s], refs[s], atol=1e-4, rtol=1e-4, msg=f"slot {s}")