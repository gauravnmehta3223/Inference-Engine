"""
Stage 1 parity tests: does YOUR model produce the same logits as Hugging Face?

    python -m pytest tests/test_parity.py -v -s

1. A tiny randomly initialized Llama, built on the fly. No download, runs on
   the CPU in a few seconds. Get this passing first.
2. The real SmolLM2-135M from models/. Skipped if the folder is missing.

If a parity test fails but all unit tests pass, the bug is in how the pieces
are wired together: Model.forward or the head reshapes in attention_block.
"""

import os

import pytest
import torch

from engine import model as M

transformers = pytest.importorskip("transformers")
from transformers import AutoModelForCausalLM, LlamaConfig, LlamaForCausalLM  # noqa: E402

SMOLLM_DIR = os.path.join("models", "SmolLM2-135M")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _load_hf(model_dir, dtype):
    try:
        model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=dtype, attn_implementation="eager")
    except TypeError:  # older transformers
        model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=dtype, attn_implementation="eager")
    return model.to(DEVICE).eval()


def _report(ours, ref):
    diff = (ours.float() - ref.float()).abs()
    print(f"\n  max |diff| = {diff.max().item():.2e}   mean |diff| = {diff.mean().item():.2e}")


def _make_tiny(tmp_path, tie, heads, kv_heads):
    torch.manual_seed(0)
    cfg = LlamaConfig(
        vocab_size=128, hidden_size=64, intermediate_size=160, num_hidden_layers=3,
        num_attention_heads=heads, num_key_value_heads=kv_heads, head_dim=64 // heads,
        max_position_embeddings=64, rms_norm_eps=1e-5, rope_theta=10000.0,
        tie_word_embeddings=tie,
    )
    hf = LlamaForCausalLM(cfg).eval()
    path = tmp_path / f"tiny_tie{tie}_h{heads}_kv{kv_heads}"
    hf.save_pretrained(path)
    return str(path)


@pytest.mark.parametrize("tie,heads,kv_heads", [(True, 4, 2), (False, 4, 4), (True, 8, 1)])
def test_tiny_random_llama(tmp_path, tie, heads, kv_heads):
    path = _make_tiny(tmp_path, tie, heads, kv_heads)
    hf = _load_hf(path, torch.float32)
    ours = M.Model(path, device=DEVICE, dtype=torch.float32)

    ids = torch.randint(0, 128, (2, 11), device=DEVICE)
    with torch.inference_mode():
        ref = hf(input_ids=ids).logits
    out = ours(ids)

    assert out.shape == ref.shape
    _report(out, ref)
    torch.testing.assert_close(out.float(), ref.float(), atol=1e-4, rtol=1e-4)


@pytest.mark.skipif(not os.path.isdir(SMOLLM_DIR), reason=f"{SMOLLM_DIR} not found")
def test_smollm2_float32():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(SMOLLM_DIR)
    ids = tok(["The history of computing began with mechanical calculators, and"], return_tensors="pt")["input_ids"].to(DEVICE)

    hf = _load_hf(SMOLLM_DIR, torch.float32)
    with torch.inference_mode():
        ref = hf(input_ids=ids).logits
    del hf

    ours = M.Model(SMOLLM_DIR, device=DEVICE, dtype=torch.float32)
    out = ours(ids)

    _report(out, ref)
    assert torch.equal(out.argmax(-1), ref.argmax(-1)), "predicted tokens differ from Hugging Face"
    torch.testing.assert_close(out.float(), ref.float(), atol=1e-3, rtol=1e-3)
