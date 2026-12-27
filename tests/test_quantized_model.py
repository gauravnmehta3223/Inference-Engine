"""
Stage 6 tests for engine/quantized_model.py. CPU only.

    python -m pytest tests/test_quantized_model.py -v
"""

import pytest
import torch

pytest.importorskip("transformers")
from transformers import LlamaConfig, LlamaForCausalLM  # noqa: E402

from engine.cached import CachedModel, generate_cached  # noqa: E402
from engine.quantization import QuantWeight  # noqa: E402
from engine.quantized_model import LINEAR_KEYS, QuantizedModel  # noqa: E402


@pytest.fixture(scope="module")
def tiny_dir(tmp_path_factory):
    torch.manual_seed(0)
    cfg = LlamaConfig(
        vocab_size=128, hidden_size=64, intermediate_size=192, num_hidden_layers=3,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=128,
        tie_word_embeddings=True,
    )
    path = tmp_path_factory.mktemp("tiny")
    LlamaForCausalLM(cfg).eval().save_pretrained(path)
    return str(path)


@pytest.fixture(scope="module")
def base(tiny_dir):
    return CachedModel(tiny_dir)


def _logits(model, ids):
    return model.forward(ids, model.new_cache(ids.shape[0], ids.shape[1]), last_only=False)


@pytest.mark.parametrize("bits,group", [(8, None), (4, 32), (4, None)])
def test_layers_are_quantized(tiny_dir, bits, group):
    qm = QuantizedModel(tiny_dir, bits=bits, group_size=group)
    for layer in qm.layers:
        for key in LINEAR_KEYS:
            assert isinstance(layer[key], QuantWeight), f"{key} not quantized"
            assert layer[key].bits == bits and layer[key].group_size == group
        assert isinstance(layer["attn_norm"], torch.Tensor) and isinstance(layer["mlp_norm"], torch.Tensor)
    assert isinstance(qm.embed, torch.Tensor)


def test_int8_logits_close_to_original(tiny_dir, base):
    qm = QuantizedModel(tiny_dir, bits=8)
    ids = torch.randint(0, 128, (2, 10))
    ref, out = _logits(base, ids), _logits(qm, ids)
    rel = (out - ref).norm() / ref.norm()
    assert rel < 0.02, f"int8 relative logit error {rel:.4f} is too large"


def test_int4_logits_reasonably_close(tiny_dir, base):
    qm = QuantizedModel(tiny_dir, bits=4, group_size=32)
    ids = torch.randint(0, 128, (2, 10))
    ref, out = _logits(base, ids), _logits(qm, ids)
    rel = (out - ref).norm() / ref.norm()
    assert rel < 0.25, f"int4 relative logit error {rel:.4f} is too large"


def test_weight_bytes(tiny_dir, base):
    def plain_bytes(m):
        total = m.embed.numel() * m.embed.element_size() + m.final_norm.numel() * m.final_norm.element_size()
        for layer in m.layers:
            total += sum(t.numel() * t.element_size() for t in layer.values())
        return total

    full = plain_bytes(base)
    q8 = QuantizedModel(tiny_dir, bits=8)
    q4 = QuantizedModel(tiny_dir, bits=4, group_size=32)
    assert isinstance(q8.weight_bytes(), int)

    linear = sum(base.layers[0][k].numel() for k in LINEAR_KEYS) * len(base.layers)
    rows = sum(base.layers[0][k].shape[0] for k in LINEAR_KEYS) * len(base.layers)
    groups = sum(base.layers[0][k].shape[0] * base.layers[0][k].shape[1] // 32 for k in LINEAR_KEYS) * len(base.layers)
    rest = full - linear * 4                                         # float32 tiny model
    assert q8.weight_bytes() == rest + linear * 1 + rows * 4         # int8 + one float32 scale per row
    assert q4.weight_bytes() == rest + linear // 2 + groups * 4      # packed int4 + one float32 scale per group


def test_generation_works_with_quantized_model(tiny_dir, base):
    qm = QuantizedModel(tiny_dir, bits=8)
    ids = torch.randint(0, 128, (1, 5))
    out = generate_cached(qm, ids, 10)
    assert out.shape == (1, 15)
    assert torch.equal(out[:, :5], ids)
