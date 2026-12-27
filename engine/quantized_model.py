"""
Stage 6, part 2: the quantized model
====================================

Your CachedModel with its transformer layers' weight matrices replaced by
QuantWeight objects. The forward pass, the KV cache and every generation
function work unchanged, because QuantWeight supports `x @ w.T`.

The embedding matrix (which is also the output layer, since SmolLM2 ties
them) and the norm weights stay in the model's dtype. That's common
practice: the embedding/output layer is sensitive to rounding, and the norms
are tiny.

Functions to implement
----------------------
 1. QuantizedModel.quantize_layers(bits, group_size)   Easy
 2. QuantizedModel.weight_bytes()                      Easy

Tests:  python -m pytest tests/test_quantized_model.py -v
"""

import torch

from engine.cached import CachedModel
from engine.quantization import QuantWeight

LINEAR_KEYS = ("q", "k", "v", "o", "gate", "up", "down")


class QuantizedModel(CachedModel):
    def __init__(self, model_dir: str, device="cpu", dtype=torch.float32, bits: int = 8, group_size=None):
        """Provided: load as usual, then quantize the layers."""
        super().__init__(model_dir, device=device, dtype=dtype)
        self.bits = bits
        self.group_size = group_size
        self.quantize_layers(bits, group_size)

    def quantize_layers(self, bits: int, group_size=None) -> None:
        """
        Replace the seven weight matrices of every layer (LINEAR_KEYS) with
        QuantWeight(w, bits=bits, group_size=group_size, dtype=self.dtype).

        Leave the norms ("attn_norm", "mlp_norm"), self.embed, self.lm_head and
        self.final_norm unchanged.

        After replacing a matrix, nothing else refers to the original tensor,
        so its memory can be freed.

        Think about it
            Which of the seven matrices hold most of the weights? (Stage 1's
            parameter count has the answer.)
        """
        for layer in self.layers:
            for key in LINEAR_KEYS:
                layer[key] = QuantWeight(layer[key], bits= bits, group_size= group_size, dtype= self.dtype)

        

    def weight_bytes(self) -> int:
        """
        Total bytes of all the model's weights, as stored:

            self.embed (counted once: lm_head is the same tensor when tied;
                        count self.lm_head separately only if it's a different tensor)
            self.final_norm
            for every layer: the two norm vectors, plus .nbytes of each QuantWeight

        For a plain tensor t, its size is t.numel() * t.element_size().

        Think about it
            With int4, how much smaller does the whole model get? Why is it
            far less than 4x for SmolLM2? (Look at what isn't quantized.)
        """
        def size(t):
            return t.nbytes if isinstance(t, QuantWeight) else t.numel() * t.element_size()

        total = size(self.embed) + size(self.final_norm)

        if self.lm_head is not self.embed:
            total += size(self.lm_head)

        for layer in self.layers:
            total += sum(size(v) for v in layer.values())

        return total 

