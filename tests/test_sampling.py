"""
Stage 4 tests. CPU only.

    python -m pytest tests/test_sampling.py -v
    python -m pytest tests/test_sampling.py -v -k top_p        # one function
"""

import math

import pytest
import torch

from engine import sampling as S

NEG_INF = float("-inf")


def _logits_from_probs(probs):
    return torch.tensor([probs]).log()


# ---------------------------------------------------------------------------
# 1. apply_temperature
# ---------------------------------------------------------------------------
def test_temperature_examples():
    x = torch.tensor([[2.0, 1.0, 0.0]])
    torch.testing.assert_close(S.apply_temperature(x, 0.5), torch.tensor([[4.0, 2.0, 0.0]]))
    torch.testing.assert_close(S.apply_temperature(x, 2.0), torch.tensor([[1.0, 0.5, 0.0]]))
    torch.testing.assert_close(S.apply_temperature(x, 1.0), x)


@pytest.mark.parametrize("t", [0.0, -1.0])
def test_temperature_invalid(t):
    with pytest.raises(ValueError):
        S.apply_temperature(torch.zeros(1, 3), t)


def test_temperature_does_not_modify_input():
    x = torch.tensor([[2.0, 1.0]])
    S.apply_temperature(x, 0.5)
    assert x.tolist() == [[2.0, 1.0]]


# ---------------------------------------------------------------------------
# 2. top_k_filter
# ---------------------------------------------------------------------------
def test_top_k_example():
    out = S.top_k_filter(torch.tensor([[1.0, 5.0, 3.0, 4.0]]), 2)
    assert out.tolist() == [[NEG_INF, 5.0, NEG_INF, 4.0]]


@pytest.mark.parametrize("k", [0, 4, 10])
def test_top_k_off(k):
    x = torch.tensor([[1.0, 5.0, 3.0, 4.0]])
    torch.testing.assert_close(S.top_k_filter(x, k), x)


def test_top_k_ties_are_kept():
    out = S.top_k_filter(torch.tensor([[3.0, 1.0, 3.0, 2.0]]), 1)
    assert out.tolist() == [[3.0, NEG_INF, 3.0, NEG_INF]]


def test_top_k_rows_independent():
    x = torch.tensor([[1.0, 2.0, 3.0], [3.0, 2.0, 1.0]])
    out = S.top_k_filter(x, 1)
    assert out.tolist() == [[NEG_INF, NEG_INF, 3.0], [3.0, NEG_INF, NEG_INF]]


def test_top_k_does_not_modify_input():
    x = torch.tensor([[1.0, 5.0, 3.0]])
    S.top_k_filter(x, 1)
    assert x.tolist() == [[1.0, 5.0, 3.0]]


# ---------------------------------------------------------------------------
# 3. top_p_filter
# ---------------------------------------------------------------------------
def _kept(out):
    return [i for i, v in enumerate(out[0].tolist()) if v != NEG_INF]


def test_top_p_examples():
    x = _logits_from_probs([0.10, 0.50, 0.05, 0.35])
    assert _kept(S.top_p_filter(x, 0.6)) == [1, 3]
    assert _kept(S.top_p_filter(x, 0.9)) == [0, 1, 3]
    assert _kept(S.top_p_filter(x, 0.3)) == [1]


def test_top_p_always_keeps_top_token():
    x = _logits_from_probs([0.2, 0.7, 0.1])
    assert _kept(S.top_p_filter(x, 1e-6)) == [1]


def test_top_p_off():
    x = _logits_from_probs([0.2, 0.7, 0.1])
    torch.testing.assert_close(S.top_p_filter(x, 1.0), x)


def test_top_p_keeps_kept_values_unchanged():
    x = _logits_from_probs([0.10, 0.50, 0.05, 0.35])
    out = S.top_p_filter(x, 0.6)
    assert out[0, 1] == x[0, 1] and out[0, 3] == x[0, 3]


def test_top_p_adapts_to_confidence():
    sure = _logits_from_probs([0.95, 0.02, 0.02, 0.01])
    unsure = _logits_from_probs([0.25, 0.25, 0.25, 0.25])
    assert len(_kept(S.top_p_filter(sure, 0.9))) == 1
    assert len(_kept(S.top_p_filter(unsure, 0.9))) == 4


def test_top_p_rows_independent():
    x = torch.cat([_logits_from_probs([0.6, 0.3, 0.1]), _logits_from_probs([0.1, 0.3, 0.6])])
    out = S.top_p_filter(x, 0.5)
    assert (out != NEG_INF).tolist() == [[True, False, False], [False, False, True]]


def test_top_p_does_not_modify_input():
    x = _logits_from_probs([0.2, 0.7, 0.1])
    before = x.clone()
    S.top_p_filter(x, 0.5)
    torch.testing.assert_close(x, before)


# ---------------------------------------------------------------------------
# 4. apply_repetition_penalty
# ---------------------------------------------------------------------------
def test_repetition_penalty_example():
    out = S.apply_repetition_penalty(torch.tensor([[2.0, -1.0, 0.5]]), torch.tensor([[0, 1, 1]]), 2.0)
    torch.testing.assert_close(out, torch.tensor([[1.0, -2.0, 0.5]]))


def test_repetition_penalty_once_per_token():
    out = S.apply_repetition_penalty(torch.tensor([[4.0, 1.0]]), torch.tensor([[0, 0, 0, 0]]), 2.0)
    torch.testing.assert_close(out, torch.tensor([[2.0, 1.0]]))


def test_repetition_penalty_rows_use_own_ids():
    x = torch.tensor([[2.0, 2.0], [2.0, 2.0]])
    out = S.apply_repetition_penalty(x, torch.tensor([[0], [1]]), 2.0)
    torch.testing.assert_close(out, torch.tensor([[1.0, 2.0], [2.0, 1.0]]))


def test_repetition_penalty_one_is_noop_and_input_untouched():
    x = torch.tensor([[2.0, -1.0]])
    torch.testing.assert_close(S.apply_repetition_penalty(x, torch.tensor([[0, 1]]), 1.0), x)
    S.apply_repetition_penalty(x, torch.tensor([[0, 1]]), 3.0)
    assert x.tolist() == [[2.0, -1.0]]


# ---------------------------------------------------------------------------
# 5. sample_next_token
# ---------------------------------------------------------------------------
def _gen(seed=0):
    g = torch.Generator()
    g.manual_seed(seed)
    return g


def test_sample_shape_dtype_and_last_position():
    logits = torch.full((2, 3, 5), -10.0)
    logits[:, -1, 4] = 10.0
    logits[:, 0, 1] = 50.0                                  # an earlier position must be ignored
    out = S.sample_next_token(logits, S.SamplingParams(temperature=1.0), generator=_gen())
    assert out.shape == (2, 1) and out.dtype == torch.long
    assert out.flatten().tolist() == [4, 4]


def test_sample_temperature_zero_is_greedy():
    logits = torch.randn(4, 1, 50)
    out = S.sample_next_token(logits, S.SamplingParams(temperature=0.0))
    assert torch.equal(out, logits[:, -1].argmax(-1, keepdim=True))


def test_sample_top_k_one_is_greedy():
    logits = torch.randn(4, 1, 50)
    for seed in range(5):
        out = S.sample_next_token(logits, S.SamplingParams(temperature=1.5, top_k=1), generator=_gen(seed))
        assert torch.equal(out, logits[:, -1].argmax(-1, keepdim=True))


def test_sample_reproducible():
    logits = torch.randn(3, 1, 100)
    p = S.SamplingParams(temperature=1.0, top_p=0.9)
    a = S.sample_next_token(logits, p, generator=_gen(7))
    b = S.sample_next_token(logits, p, generator=_gen(7))
    assert torch.equal(a, b)


def test_sample_frequencies_match_distribution():
    torch.manual_seed(0)
    base = torch.tensor([2.0, 1.0, 0.5, 0.0, -1.0])
    temperature = 0.7
    n = 20000
    logits = base.expand(n, 1, 5).clone()
    out = S.sample_next_token(logits, S.SamplingParams(temperature=temperature), generator=_gen(1))
    freq = torch.bincount(out.flatten(), minlength=5).float() / n
    expected = torch.softmax(base / temperature, dim=-1)
    torch.testing.assert_close(freq, expected, atol=0.015, rtol=0)


def test_sample_respects_top_k_support():
    n = 5000
    logits = torch.tensor([3.0, 2.9, 2.8, 0.0, -1.0]).expand(n, 1, 5).clone()
    out = S.sample_next_token(logits, S.SamplingParams(temperature=1.0, top_k=2), generator=_gen(2))
    assert set(out.flatten().tolist()) <= {0, 1}
    assert len(set(out.flatten().tolist())) == 2


def test_sample_respects_top_p_support():
    n = 5000
    probs = [0.10, 0.50, 0.05, 0.35]
    logits = torch.tensor(probs).log().expand(n, 1, 4).clone()
    out = S.sample_next_token(logits, S.SamplingParams(temperature=1.0, top_p=0.6), generator=_gen(3))
    assert set(out.flatten().tolist()) == {1, 3}


def test_sample_repetition_penalty_changes_choice():
    logits = torch.tensor([[[5.0, 4.0, 0.0]]])
    ids = torch.tensor([[0]])
    out = S.sample_next_token(logits, S.SamplingParams(temperature=0.0, repetition_penalty=2.0), ids=ids)
    assert out.item() == 1                                      # 5 / 2 = 2.5 < 4


# ---------------------------------------------------------------------------
# 6. generate_sampled (tiny random model)
# ---------------------------------------------------------------------------
pytest.importorskip("transformers")
from transformers import LlamaConfig, LlamaForCausalLM  # noqa: E402

from engine.cached import CachedModel, generate_cached  # noqa: E402


@pytest.fixture(scope="module")
def cm(tmp_path_factory):
    torch.manual_seed(0)
    cfg = LlamaConfig(
        vocab_size=128, hidden_size=64, intermediate_size=160, num_hidden_layers=3,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=128,
        tie_word_embeddings=True,
    )
    path = tmp_path_factory.mktemp("tiny")
    LlamaForCausalLM(cfg).eval().save_pretrained(path)
    return CachedModel(str(path))


def test_generate_sampled_greedy_matches_cached(cm):
    ids = torch.randint(0, 128, (2, 6))
    out = S.generate_sampled(cm, ids, 20, S.SamplingParams(temperature=0.0))
    assert torch.equal(out, generate_cached(cm, ids, 20))


def test_generate_sampled_seeded(cm):
    ids = torch.randint(0, 128, (2, 5))
    p = S.SamplingParams(temperature=1.0, top_p=0.95)
    a = S.generate_sampled(cm, ids, 25, p, generator=_gen(11))
    b = S.generate_sampled(cm, ids, 25, p, generator=_gen(11))
    c = S.generate_sampled(cm, ids, 25, p, generator=_gen(12))
    assert torch.equal(a, b), "same seed must give the same output"
    assert not torch.equal(a, c), "different seeds should (almost surely) give different outputs"
    assert torch.equal(a[:, :5], ids)


def test_generate_sampled_repetition_penalty_reduces_repeats(cm):
    ids = torch.randint(0, 128, (1, 4))
    plain = S.generate_sampled(cm, ids, 40, S.SamplingParams(temperature=0.0))
    penal = S.generate_sampled(cm, ids, 40, S.SamplingParams(temperature=0.0, repetition_penalty=5.0))
    assert len(set(penal[0, 4:].tolist())) >= len(set(plain[0, 4:].tolist()))


def test_generate_sampled_step_times_zero_and_eos(cm):
    ids = torch.randint(0, 128, (1, 4))
    times = []
    out = S.generate_sampled(cm, ids, 6, S.SamplingParams(), generator=_gen(0), step_times=times)
    assert out.shape == (1, 10) and len(times) == 6
    assert torch.equal(S.generate_sampled(cm, ids, 0, S.SamplingParams()), ids)

    full = S.generate_sampled(cm, ids, 20, S.SamplingParams(temperature=0.0))
    eos = int(full[0, 4 + 2])
    stopped = S.generate_sampled(cm, ids, 20, S.SamplingParams(temperature=0.0), eos_token_id=eos)
    first = (full[0, 4:] == eos).nonzero()[0].item()
    assert stopped.shape[1] == 4 + first + 1


def test_sampling_params_validation():
    for bad in (dict(temperature=-1), dict(top_k=-1), dict(top_p=0.0), dict(top_p=1.5), dict(repetition_penalty=0)):
        with pytest.raises(ValueError):
            S.SamplingParams(**bad)
