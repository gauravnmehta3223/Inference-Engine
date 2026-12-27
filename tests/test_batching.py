"""
Stage 5 tests for engine/batching.py. CPU only.

    python -m pytest tests/test_batching.py -v
    python -m pytest tests/test_batching.py -v -k left_pad        # one function
"""

import pytest
import torch

from engine import batching as B

T_, F_ = True, False


# ---------------------------------------------------------------------------
# 1. left_pad
# ---------------------------------------------------------------------------
def test_left_pad_example():
    ids, mask = B.left_pad([[5, 6, 7], [8]], pad_id=0)
    assert ids.tolist() == [[5, 6, 7], [0, 0, 8]]
    assert mask.tolist() == [[T_, T_, T_], [F_, F_, T_]]
    assert ids.dtype == torch.long and mask.dtype == torch.bool


def test_left_pad_equal_lengths_and_pad_id():
    ids, mask = B.left_pad([[1, 2], [3, 4]], pad_id=9)
    assert ids.tolist() == [[1, 2], [3, 4]] and mask.all()
    ids, _ = B.left_pad([[1], [2, 3, 4]], pad_id=9)
    assert ids.tolist() == [[9, 9, 1], [2, 3, 4]]


# ---------------------------------------------------------------------------
# 2. position_ids_from_mask
# ---------------------------------------------------------------------------
def test_position_ids_examples():
    m = torch.tensor([[T_, T_, T_], [F_, F_, T_]])
    assert B.position_ids_from_mask(m).tolist() == [[0, 1, 2], [0, 0, 0]]
    assert B.position_ids_from_mask(torch.tensor([[F_, T_, T_]])).tolist() == [[0, 0, 1]]
    assert B.position_ids_from_mask(m).dtype == torch.long


# ---------------------------------------------------------------------------
# 3. generate_batched (static batching) on a tiny model
# ---------------------------------------------------------------------------
pytest.importorskip("transformers")
from transformers import LlamaConfig, LlamaForCausalLM  # noqa: E402

from engine.batched_model import BatchedModel  # noqa: E402
from engine.cached import CachedModel, generate_cached  # noqa: E402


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
    return BatchedModel(tiny_dir)


@pytest.fixture(scope="module")
def cm(tiny_dir):
    return CachedModel(tiny_dir)


def _prompts(seed, lengths):
    g = torch.Generator().manual_seed(seed)
    return [torch.randint(1, 128, (n,), generator=g).tolist() for n in lengths]


def _alone(cm, prompt, n):
    out = generate_cached(cm, torch.tensor([prompt]), n)
    return out[0, len(prompt):].tolist()


def test_generate_batched_matches_alone(bm, cm):
    prompts = _prompts(2, [6, 2, 9, 4])
    outs = B.generate_batched(bm, prompts, 15, pad_id=0)
    assert len(outs) == 4
    for i, p in enumerate(prompts):
        assert outs[i] == _alone(cm, p, 15), f"request {i} differs from running it alone"


def test_generate_batched_per_request_limits(bm, cm):
    prompts = _prompts(3, [5, 3, 8])
    outs = B.generate_batched(bm, prompts, [4, 12, 1], pad_id=0)
    assert [len(o) for o in outs] == [4, 12, 1]
    for i, (p, n) in enumerate(zip(prompts, [4, 12, 1])):
        assert outs[i] == _alone(cm, p, n)


def test_generate_batched_eos_per_request(bm, cm):
    prompts = _prompts(4, [4, 6])
    full = [_alone(cm, p, 20) for p in prompts]
    eos = full[0][3]
    outs = B.generate_batched(bm, prompts, 20, pad_id=0, eos_token_id=eos)
    for i in range(2):
        cut = full[i].index(eos) + 1 if eos in full[i] else 20
        assert outs[i] == full[i][:cut]


def test_generate_batched_step_times(bm):
    times = []
    B.generate_batched(bm, _prompts(5, [3, 5]), 6, pad_id=0, step_times=times)
    assert len(times) == 6


# ---------------------------------------------------------------------------
# 4-5. continuous batching
# ---------------------------------------------------------------------------
def test_prefill_into_slot(cm):
    cb = B.ContinuousBatcher(cm, n_slots=2, max_len=20)
    p = _prompts(7, [6])[0]
    first = cb._prefill_into_slot(1, p)
    assert isinstance(first, int)
    assert first == _alone(cm, p, 1)[0]
    assert cb.cache.lengths.tolist() == [0, 6]


def test_continuous_matches_alone(cm):
    prompts = _prompts(8, [4, 7, 3, 5, 6, 2])
    limits = [3, 15, 6, 1, 10, 8]
    cb = B.ContinuousBatcher(cm, n_slots=2, max_len=32)
    outs = cb.run(list(zip(prompts, limits)))
    for i, (p, n) in enumerate(zip(prompts, limits)):
        assert outs[i] == _alone(cm, p, n), f"request {i} differs from running it alone"


def test_continuous_reuses_slots_early(cm):
    prompts = _prompts(9, [3, 3, 3, 3])
    limits = [2, 20, 2, 2]                           # one long request, three short
    cb = B.ContinuousBatcher(cm, n_slots=2, max_len=32)
    cb.run(list(zip(prompts, limits)))
    # the long request needs 19 decode steps; the short ones finish alongside it
    assert cb.decode_steps == 19
    assert max(cb.finish_step[i] for i in (0, 2, 3)) < cb.finish_step[1]


def test_continuous_eos_and_validation(cm):
    prompts = _prompts(10, [4, 5])
    full = [_alone(cm, p, 20) for p in prompts]
    eos = full[1][2]
    cb = B.ContinuousBatcher(cm, n_slots=2, max_len=32)
    outs = cb.run(list(zip(prompts, [20, 20])), eos_token_id=eos)
    for i in range(2):
        cut = full[i].index(eos) + 1 if eos in full[i] else 20
        assert outs[i] == full[i][:cut]
    with pytest.raises(ValueError):
        cb.run([(prompts[0], 40)])