"""
Stage 7 tests for engine/drafters.py and KVCache.truncate. CPU only.

    python -m pytest tests/test_drafters.py -v
"""

import pytest
import torch

from engine.drafters import ModelDrafter, NgramDrafter
from engine.kv_cache import KVCache


# ---------------------------------------------------------------------------
# KVCache.truncate
# ---------------------------------------------------------------------------
def test_truncate_rolls_back_length():
    c = KVCache(2, 1, 2, 10, 4)
    k = torch.randn(1, 2, 6, 4)
    c.update(0, k, k)
    c.advance(6)
    c.truncate(4)
    assert c.length == 4
    new = torch.randn(1, 2, 1, 4)
    ka, _ = c.update(0, new, new)
    assert ka.shape == (1, 2, 5, 4)
    torch.testing.assert_close(ka[:, :, :4], k[:, :, :4])
    torch.testing.assert_close(ka[:, :, 4:], new)


@pytest.mark.parametrize("bad", [-1, 7])
def test_truncate_invalid(bad):
    c = KVCache(1, 1, 1, 10, 2)
    c.advance(6)
    with pytest.raises(ValueError):
        c.truncate(bad)


def test_truncate_same_length_is_fine():
    c = KVCache(1, 1, 1, 10, 2)
    c.advance(3)
    c.truncate(3)
    assert c.length == 3


# ---------------------------------------------------------------------------
# 1. NgramDrafter
# ---------------------------------------------------------------------------
def test_ngram_example():
    assert NgramDrafter(3).propose([5, 6, 7, 8, 9, 5, 6, 7], 2) == [8, 9]


def test_ngram_no_match_and_zero_k():
    d = NgramDrafter(3)
    assert d.propose([1, 2, 3], 2) == []
    assert d.propose([5, 6, 5, 6], 0) == []


def test_ngram_prefers_longer_pattern():
    # the 1-gram [3] last appeared before 9, but the 2-gram [2, 3] appeared before 7
    ids = [2, 3, 7, 1, 3, 9, 0, 2, 3]
    assert NgramDrafter(2).propose(ids, 1) == [7]


def test_ngram_prefers_most_recent_match():
    ids = [4, 1, 4, 2, 4]
    assert NgramDrafter(1).propose(ids, 1) == [2]


def test_ngram_respects_k_and_end_of_text():
    ids = [1, 2, 3, 4, 1, 2]
    assert NgramDrafter(2).propose(ids, 3) == [3, 4, 1]
    assert NgramDrafter(2).propose([1, 2, 1, 2], 5) == [1, 2]


def test_ngram_returns_ints_list():
    out = NgramDrafter(2).propose([1, 2, 3, 1, 2], 2)
    assert isinstance(out, list) and all(isinstance(t, int) for t in out)


# ---------------------------------------------------------------------------
# 2-3. ModelDrafter (tiny model)
# ---------------------------------------------------------------------------
pytest.importorskip("transformers")
from transformers import LlamaConfig, LlamaForCausalLM  # noqa: E402

from engine.cached import CachedModel, generate_cached  # noqa: E402


@pytest.fixture(scope="module")
def draft_model(tmp_path_factory):
    torch.manual_seed(1)
    cfg = LlamaConfig(
        vocab_size=64, hidden_size=32, intermediate_size=96, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=128,
        tie_word_embeddings=True,
    )
    path = tmp_path_factory.mktemp("draft")
    LlamaForCausalLM(cfg).eval().save_pretrained(path)
    return CachedModel(str(path))


def _greedy(model, ids, k):
    return generate_cached(model, torch.tensor([ids]), k)[0, len(ids):].tolist()


def test_model_drafter_matches_greedy(draft_model):
    d = ModelDrafter(draft_model)
    d.reset(64)
    ids = [3, 9, 14, 2]
    out = d.propose(ids, 5)
    assert out == _greedy(draft_model, ids, 5)
    assert all(isinstance(t, int) for t in out)
    assert d.cache.length == len(ids) + 5 - 1


def test_model_drafter_zero_k(draft_model):
    d = ModelDrafter(draft_model)
    d.reset(32)
    assert d.propose([1, 2, 3], 0) == []
    assert d.cache.length == 0


def test_model_drafter_rollback_then_continue(draft_model):
    d = ModelDrafter(draft_model)
    d.reset(64)
    ids = [5, 6, 7]
    first = d.propose(ids, 4)
    # pretend only 1 draft token was accepted, then a different token was chosen
    confirmed = ids + first[:1] + [11]
    d.rollback(len(ids) + 1)
    assert d.cache.length == len(ids) + 1
    assert d.propose(confirmed, 3) == _greedy(draft_model, confirmed, 3)


def test_model_drafter_rollback_after_full_accept(draft_model):
    d = ModelDrafter(draft_model)
    d.reset(64)
    ids = [5, 6, 7]
    first = d.propose(ids, 3)
    confirmed = ids + first + [20]
    d.rollback(len(ids) + 3)                    # everything accepted
    assert d.cache.length == len(ids) + 3 - 1, "nothing to remove: the last draft token was never fed in"
    assert d.propose(confirmed, 2) == _greedy(draft_model, confirmed, 2)
