"""
Stage 6 tests for engine/evaluation.py. CPU only.

    python -m pytest tests/test_evaluation.py -v
"""

import math

import pytest
import torch
import torch.nn.functional as F

from engine.evaluation import perplexity


class UniformModel:
    """Spreads probability evenly over V tokens: perplexity must be exactly V."""

    device = torch.device("cpu")

    def __init__(self, vocab):
        self.vocab = vocab
        self.calls = []

    def new_cache(self, batch, max_len):
        return None

    def forward(self, ids, cache, last_only=False):
        self.calls.append(ids.shape[1])
        return torch.zeros(1, ids.shape[1], self.vocab)


def test_uniform_model_has_perplexity_vocab():
    assert perplexity(UniformModel(50), torch.randint(0, 50, (100,)), window=16) == pytest.approx(50.0)


def test_windows_cover_the_text():
    m = UniformModel(10)
    perplexity(m, torch.randint(0, 10, (100,)), window=32)
    assert m.calls == [32, 32, 32, 4]


def test_skips_one_token_chunk():
    m = UniformModel(10)
    perplexity(m, torch.randint(0, 10, (65,)), window=32)
    assert m.calls == [32, 32]


def test_returns_float():
    assert isinstance(perplexity(UniformModel(7), torch.randint(0, 7, (20,)), window=8), float)


pytest.importorskip("transformers")
from transformers import LlamaConfig, LlamaForCausalLM  # noqa: E402

from engine.cached import CachedModel  # noqa: E402


def test_matches_manual_computation(tmp_path):
    torch.manual_seed(0)
    cfg = LlamaConfig(
        vocab_size=128, hidden_size=64, intermediate_size=160, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=128,
        tie_word_embeddings=True,
    )
    LlamaForCausalLM(cfg).eval().save_pretrained(tmp_path)
    cm = CachedModel(str(tmp_path))
    ids = torch.randint(0, 128, (70,))

    nll, count = 0.0, 0
    for start in (0, 32, 64):
        chunk = ids[start:start + 32]
        logits = cm.forward(chunk[None], cm.new_cache(1, len(chunk)), last_only=False)
        nll += F.cross_entropy(logits[0, :-1].float(), chunk[1:], reduction="sum").item()
        count += len(chunk) - 1
    assert perplexity(cm, ids, window=32) == pytest.approx(math.exp(nll / count), rel=1e-5)
