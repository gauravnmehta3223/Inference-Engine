"""
Stage 6, part 3: measuring quality
==================================

Quantization changes the model's outputs, so exact-match tests no longer
apply. Instead, measure how well the model predicts real text.

Perplexity = exp(average negative log-likelihood of each next token).
Lower is better. A model that spreads its probability evenly over V tokens
has perplexity V; a perfect model has 1.

Functions to implement
----------------------
 1. perplexity(model, ids, window)    Medium

Tests:  python -m pytest tests/test_evaluation.py -v
"""

import math

import torch
import torch.nn.functional as F


def perplexity(model, ids: torch.Tensor, window: int = 512) -> float:
    """
    Perplexity of `model` on a long token sequence, in non-overlapping windows.

    Inputs
        model   anything with new_cache(batch, max_len) and
                forward(input_ids, cache, last_only=False) -> logits (1, T, V)
                (your CachedModel and QuantizedModel)
        ids     (N,) torch.long  the whole tokenized text
        window  tokens per forward pass (keep it within the model's context)
    Output
        a Python float

    Steps
        total_nll = 0.0, count = 0
        for each chunk = ids[start : start + window], start = 0, window, 2*window, ...
            skip chunks shorter than 2 tokens (nothing to predict)
            cache = model.new_cache(1, len(chunk))
            logits = model.forward(chunk[None], cache, last_only=False)   # (1, L, V)
            the logits at positions 0 .. L-2 predict tokens 1 .. L-1:
                total_nll += F.cross_entropy(logits[0, :-1].float(), chunk[1:], reduction="sum")
                count     += L - 1
        return exp(total_nll / count)

    Requirements
    - Move each chunk to the model's device (model.device).
    - Compute the loss in float32.
    - Run under torch.inference_mode().

    Think about it
        The first token of every window has no context, and early tokens
        have little. How does the window size affect the result, and why must
        every variant you compare use the same windows?
    """
    total_nll, count = 0.0, 0
    device = getattr(model, "device", ids.device)

    with torch.inference_mode():
        for start in range(0, ids.numel(), window):
            chunk = ids[start: start + window].to(device)
            if chunk.numel() < 2:
                continue

            cache = model.new_cache(1, chunk.numel())
            logits = model.forward(chunk[None], cache, last_only = False)

            total_nll += float(F.cross_entropy(logits[0, : -1].float(), chunk[1:], reduction = "sum"))
            count += chunk.numel() - 1

    return math.exp(total_nll / count)
