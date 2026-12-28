"""
Stage 7 tests for engine/speculative.py. CPU only.

    python -m pytest tests/test_speculative.py -v
"""

import pytest
import torch

from engine.speculative import verify_greedy


# ---------------------------------------------------------------------------
# 1. verify_greedy
# ---------------------------------------------------------------------------
def _logits_for(preds, vocab=10):
    x = torch.zeros(len(preds), vocab)
    for i, p in enumerate(preds):
        x[i, p] = 1.0
    return x


@pytest.mark.parametrize("draft,expected", [
    ([4, 7], (2, 2)),
    ([4, 9], (1, 7)),
    ([5, 7], (0, 4)),
    ([], (0, 4)),
])
def test_verify_examples(draft, expected):
    preds = [4, 7, 2][: len(draft) + 1]
    n, nxt = verify_greedy(_logits_for(preds), draft)
    assert (n, nxt) == expected
    assert isinstance(nxt, int)


# ---------------------------------------------------------------------------
# 2. generate_speculative (tiny models)
# ---------------------------------------------------------------------------
pytest.importorskip("transformers")
from transformers import LlamaConfig, LlamaForCausalLM  # noqa: E402

from engine.cached import CachedModel, generate_cached  # noqa: E402
from engine.drafters import ModelDrafter, NgramDrafter  # noqa: E402
from engine.speculative import generate_speculative  # noqa: E402


def _tiny(tmp_path_factory, name, seed, layers):
    torch.manual_seed(seed)
    cfg = LlamaConfig(
        vocab_size=64, hidden_size=32, intermediate_size=96, num_hidden_layers=layers,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=256,
        tie_word_embeddings=True,
    )
    path = tmp_path_factory.mktemp(name)
    LlamaForCausalLM(cfg).eval().save_pretrained(path)
    return CachedModel(str(path))


@pytest.fixture(scope="module")
def target(tmp_path_factory):
    return _tiny(tmp_path_factory, "target", 0, 3)


@pytest.fixture(scope="module")
def other_draft(tmp_path_factory):
    return _tiny(tmp_path_factory, "draft", 1, 2)


def _prompt(seed, n=6):
    return torch.randint(0, 64, (1, n), generator=torch.Generator().manual_seed(seed))


@pytest.mark.parametrize("k", [1, 3, 5])
def test_matches_target_with_model_drafter(target, other_draft, k):
    ids = _prompt(0)
    out = generate_speculative(target, ModelDrafter(other_draft), ids, 25, k=k)
    assert torch.equal(out, generate_cached(target, ids, 25))


@pytest.mark.parametrize("k", [2, 4])
def test_matches_target_with_ngram_drafter(target, k):
    ids = _prompt(1)
    out = generate_speculative(target, NgramDrafter(3), ids, 40, k=k)
    assert torch.equal(out, generate_cached(target, ids, 40))


def test_perfect_drafter_accepts_everything(target):
    ids = _prompt(2)
    stats = {}
    out = generate_speculative(target, ModelDrafter(target), ids, 21, k=4, stats=stats)
    assert torch.equal(out, generate_cached(target, ids, 21))
    assert stats["accepted"] == stats["proposed"] == 16, "4 iterations x 4 draft tokens, all accepted"
    assert stats["target_forwards"] == 1 + 4, "prefill + 4 iterations of 5 tokens each"


def test_exact_length_and_zero(target, other_draft):
    ids = _prompt(3)
    for n in (1, 2, 7):
        assert generate_speculative(target, ModelDrafter(other_draft), ids, n, k=4).shape == (1, 6 + n)
    assert torch.equal(generate_speculative(target, NgramDrafter(), ids, 0), ids)


def test_eos(target, other_draft):
    ids = _prompt(4)
    full = generate_cached(target, ids, 30)[0, 6:].tolist()
    eos = full[5]
    out = generate_speculative(target, ModelDrafter(other_draft), ids, 30, k=4, eos_token_id=eos)
    assert out[0, 6:].tolist() == full[: full.index(eos) + 1]


def test_stats_are_filled(target, other_draft):
    stats = {}
    generate_speculative(target, ModelDrafter(other_draft), _prompt(5), 20, k=3, stats=stats)
    assert set(stats) >= {"target_forwards", "proposed", "accepted"}
    assert 0 <= stats["accepted"] <= stats["proposed"]
    assert stats["target_forwards"] <= 20
