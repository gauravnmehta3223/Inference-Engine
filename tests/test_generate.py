"""
Stage 2 tests. CPU only; the last test uses models/SmolLM2-135M if present.

    python -m pytest tests/test_generate.py -v
    python -m pytest tests/test_generate.py -v -k tokens_processed   # one function
"""

import os

import pytest
import torch

from engine import generate as G


# ---------------------------------------------------------------------------
# 1-2. tokens_processed_*
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("p,n,expected", [(10, 1, 10), (10, 3, 33), (10, 0, 0), (1, 5, 15), (100, 1000, 599500)])
def test_tokens_processed_naive(p, n, expected):
    assert G.tokens_processed_naive(p, n) == expected


@pytest.mark.parametrize("p,n,expected", [(10, 1, 10), (10, 3, 12), (10, 0, 0), (1, 5, 5), (100, 1000, 1099)])
def test_tokens_processed_cached(p, n, expected):
    assert G.tokens_processed_cached(p, n) == expected


def test_tokens_processed_naive_matches_loop():
    for p in (1, 7, 32):
        for n in (0, 1, 2, 9, 50):
            assert G.tokens_processed_naive(p, n) == sum(p + i for i in range(n))


@pytest.mark.parametrize("fn", [G.tokens_processed_naive, G.tokens_processed_cached])
@pytest.mark.parametrize("p,n", [(0, 5), (-1, 5), (5, -1)])
def test_tokens_processed_invalid(fn, p, n):
    with pytest.raises(ValueError):
        fn(p, n)


def test_tokens_processed_returns_int():
    assert isinstance(G.tokens_processed_naive(10, 3), int)
    assert isinstance(G.tokens_processed_cached(10, 3), int)


# ---------------------------------------------------------------------------
# 3. greedy_next_token
# ---------------------------------------------------------------------------
def test_greedy_next_token_uses_last_position():
    logits = torch.zeros(2, 3, 5)
    logits[0, -1, 4] = 1.0
    logits[1, -1, 2] = 1.0
    logits[0, 0, 1] = 9.0          # an earlier position must be ignored
    out = G.greedy_next_token(logits)
    assert out.shape == (2, 1)
    assert out.dtype == torch.long
    assert out.flatten().tolist() == [4, 2]


def test_greedy_next_token_tie_goes_to_smallest_id():
    logits = torch.zeros(1, 1, 6)
    logits[0, 0, 3] = logits[0, 0, 1] = 2.0
    assert G.greedy_next_token(logits).item() == 1


# ---------------------------------------------------------------------------
# 4. generate_naive (with a fake model whose next token is last + 1)
# ---------------------------------------------------------------------------
class CountingModel:
    """Predicts (last token + 1) % V and records the length of every input."""

    def __init__(self, vocab=20):
        self.vocab = vocab
        self.seen_lengths = []

    def __call__(self, ids):
        self.seen_lengths.append(ids.shape[1])
        b, t = ids.shape
        logits = torch.zeros(b, t, self.vocab)
        nxt = (ids[:, -1] + 1) % self.vocab
        logits[torch.arange(b), -1, nxt] = 1.0
        return logits


def test_generate_naive_appends_tokens():
    out = G.generate_naive(CountingModel(), torch.tensor([[3, 4]]), max_new_tokens=4)
    assert out.tolist() == [[3, 4, 5, 6, 7, 8]]


def test_generate_naive_is_naive():
    model = CountingModel()
    G.generate_naive(model, torch.tensor([[1, 2, 3]]), max_new_tokens=5)
    assert model.seen_lengths == [3, 4, 5, 6, 7], "each step must pass the FULL sequence to the model"


def test_generate_naive_batch():
    out = G.generate_naive(CountingModel(), torch.tensor([[1, 2], [10, 11]]), max_new_tokens=3)
    assert out.tolist() == [[1, 2, 3, 4, 5], [10, 11, 12, 13, 14]]


def test_generate_naive_zero_tokens():
    prompt = torch.tensor([[5, 6, 7]])
    out = G.generate_naive(CountingModel(), prompt, max_new_tokens=0)
    assert out.tolist() == prompt.tolist()


def test_generate_naive_does_not_modify_input():
    prompt = torch.tensor([[5, 6]])
    before = prompt.clone()
    G.generate_naive(CountingModel(), prompt, max_new_tokens=3)
    assert torch.equal(prompt, before)


def test_generate_naive_stops_at_eos():
    model = CountingModel()
    out = G.generate_naive(model, torch.tensor([[2]]), max_new_tokens=10, eos_token_id=5)
    assert out.tolist() == [[2, 3, 4, 5]], "stop after producing eos, and keep it"
    assert len(model.seen_lengths) == 3


def test_generate_naive_batch_waits_for_every_sequence():
    out = G.generate_naive(CountingModel(), torch.tensor([[3], [1]]), max_new_tokens=10, eos_token_id=5)
    # Row 0 produces 5 at step 2 and row 1 at step 4. The loop stops only at a step where
    # EVERY row's newest token is eos, which never happens here, so all 10 tokens are made.
    assert out.shape == (2, 11)


def test_generate_naive_step_times():
    times = []
    G.generate_naive(CountingModel(), torch.tensor([[1, 2]]), max_new_tokens=6, step_times=times)
    assert len(times) == 6
    assert all(isinstance(t, float) and 0 <= t < 1 for t in times)


def test_generate_naive_no_step_times_by_default():
    G.generate_naive(CountingModel(), torch.tensor([[1]]), max_new_tokens=2)   # must not fail


# ---------------------------------------------------------------------------
# 5. fit_quadratic
# ---------------------------------------------------------------------------
def test_fit_quadratic_example():
    c0, c1, c2 = G.fit_quadratic([1, 2, 3, 4], [6, 11, 18, 27])
    assert c0 == pytest.approx(3.0, abs=1e-8)
    assert c1 == pytest.approx(2.0, abs=1e-8)
    assert c2 == pytest.approx(1.0, abs=1e-8)
    assert all(isinstance(c, float) for c in (c0, c1, c2))


def test_fit_quadratic_linear_data():
    t = [10, 20, 30, 40, 50]
    c0, c1, c2 = G.fit_quadratic(t, [0.5 + 0.01 * x for x in t])
    assert c0 == pytest.approx(0.5) and c1 == pytest.approx(0.01) and c2 == pytest.approx(0.0, abs=1e-10)


@pytest.mark.parametrize("x,y", [([1, 2], [1, 2]), ([1, 2, 3], [1, 2])])
def test_fit_quadratic_invalid(x, y):
    with pytest.raises(ValueError):
        G.fit_quadratic(x, y)


# ---------------------------------------------------------------------------
# Parity: your naive greedy loop + your Stage 1 model == Hugging Face greedy
# ---------------------------------------------------------------------------
transformers = pytest.importorskip("transformers")
from transformers import AutoModelForCausalLM, LlamaConfig, LlamaForCausalLM  # noqa: E402

from engine.model import Model  # noqa: E402

SMOLLM_DIR = os.path.join("models", "SmolLM2-135M")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _hf_greedy(hf, ids, n):
    hf.generation_config.eos_token_id = None
    with torch.inference_mode():
        return hf.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=n, do_sample=False, pad_token_id=0)


def test_matches_hf_greedy_tiny(tmp_path):
    torch.manual_seed(0)
    cfg = LlamaConfig(
        vocab_size=128, hidden_size=64, intermediate_size=160, num_hidden_layers=3,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=64,
        tie_word_embeddings=True,
    )
    LlamaForCausalLM(cfg).eval().save_pretrained(tmp_path)
    try:
        hf = AutoModelForCausalLM.from_pretrained(tmp_path, dtype=torch.float32, attn_implementation="eager").to(DEVICE).eval()
    except TypeError:
        hf = AutoModelForCausalLM.from_pretrained(tmp_path, torch_dtype=torch.float32, attn_implementation="eager").to(DEVICE).eval()
    ours = Model(str(tmp_path), device=DEVICE, dtype=torch.float32)

    ids = torch.randint(0, 128, (2, 6), device=DEVICE)
    assert torch.equal(G.generate_naive(ours, ids, 15), _hf_greedy(hf, ids, 15))


@pytest.mark.skipif(not os.path.isdir(SMOLLM_DIR), reason=f"{SMOLLM_DIR} not found")
def test_matches_hf_greedy_smollm2():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(SMOLLM_DIR)
    ids = tok(["The history of computing began with mechanical calculators, and"], return_tensors="pt")["input_ids"].to(DEVICE)
    try:
        hf = AutoModelForCausalLM.from_pretrained(SMOLLM_DIR, dtype=torch.float32, attn_implementation="eager").to(DEVICE).eval()
    except TypeError:
        hf = AutoModelForCausalLM.from_pretrained(SMOLLM_DIR, torch_dtype=torch.float32, attn_implementation="eager").to(DEVICE).eval()
    ref = _hf_greedy(hf, ids, 20)
    del hf

    ours = G.generate_naive(Model(SMOLLM_DIR, device=DEVICE, dtype=torch.float32), ids, 20)
    print("\n  ours:", repr(tok.decode(ours[0], skip_special_tokens=True)))
    print("  HF:  ", repr(tok.decode(ref[0], skip_special_tokens=True)))
    assert torch.equal(ours, ref)
