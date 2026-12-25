"""
Stage 2: The Naive Generation Loop
==================================

Problem
-------
Your Model from Stage 1 predicts the next token. Turn it into a text
generator the simplest possible way: at every step, run the WHOLE sequence
(prompt + everything generated so far) through the model, take the most
likely next token, append it, and repeat.

Then measure how the cost of each step grows with the sequence length, and
explain the curve.

Functions to implement, in this order
-------------------------------------
 1. tokens_processed_naive(prompt_len, new_tokens)    Easy
 2. tokens_processed_cached(prompt_len, new_tokens)   Easy
 3. greedy_next_token(logits)                          Easy
 4. generate_naive(model, input_ids, max_new_tokens,
                   eos_token_id=None, step_times=None) Medium
 5. fit_quadratic(seq_lens, times)                     Easy

Run the tests (CPU is fine; the last one uses models/SmolLM2-135M if present):
    python -m pytest tests/test_generate.py -v

Run the experiment on your GPU (no changes needed in that file):
    python -m benchmarks.stage2_naive
"""

import time

import numpy as np
import torch


# ---------------------------------------------------------------------------
# 1. tokens_processed_naive
# ---------------------------------------------------------------------------
def tokens_processed_naive(prompt_len: int, new_tokens: int) -> int:
    """
    How many token positions does the model process IN TOTAL when the naive
    loop generates `new_tokens` tokens from a prompt of `prompt_len` tokens?

    Step 1 processes the prompt (prompt_len positions) and produces token 1.
    Step 2 processes prompt_len + 1 positions and produces token 2.
    ...
    Step n processes prompt_len + n - 1 positions.

    Requirements
    - Return an int. Use a closed-form formula, not a loop.
    - Raise ValueError if prompt_len < 1 or new_tokens < 0.

    Examples
        tokens_processed_naive(10, 1)   -> 10
        tokens_processed_naive(10, 3)   -> 10 + 11 + 12 = 33
        tokens_processed_naive(10, 0)   -> 0

    Think about it
        Which term of your formula grows like new_tokens squared?
    """
    if prompt_len < 1 or new_tokens < 0:
        raise ValueError("prompt_len must be >= 1 and new_tokens must be >= 0")

    n = new_tokens
    return n * prompt_len + n *(n-1)//2


# ---------------------------------------------------------------------------
# 2. tokens_processed_cached
# ---------------------------------------------------------------------------
def tokens_processed_cached(prompt_len: int, new_tokens: int) -> int:
    """
    The same count for a generator with a KV cache (Stage 3), where each
    position is processed exactly once:

        step 1: the whole prompt (prefill)
        every later step: only the 1 newest token

    Requirements
    - Same validation as tokens_processed_naive.
    - new_tokens = 0 means nothing is processed.

    Examples
        tokens_processed_cached(10, 1)  -> 10
        tokens_processed_cached(10, 3)  -> 10 + 1 + 1 = 12
        tokens_processed_cached(10, 0)  -> 0

    Think about it
        For a 10-token prompt and 1,000 new tokens, how many times more work
        does the naive loop do?
    """
    if prompt_len < 1 or new_tokens < 0:
        raise ValueError("prompt_len must be >= 1 and new_tokens must be >= 0")
    if new_tokens == 0:
        return 0
    return prompt_len + new_tokens - 1


# ---------------------------------------------------------------------------
# 3. greedy_next_token
# ---------------------------------------------------------------------------
def greedy_next_token(logits: torch.Tensor) -> torch.Tensor:
    """
    Pick the most likely next token for every sequence in the batch.

    Input
        logits  (B, T, V)   the model's output for every position
    Output
        (B, 1)  torch.long  the argmax of the LAST position only

    Requirements
    - Use only the last position: logits[:, -1, :].
    - Keep the output 2-D, (B, 1), so it can be concatenated onto input_ids.
    - Ties go to the smallest token id (torch.argmax already does this).

    Think about it
        The model computed logits for all T positions, and you just threw
        T - 1 of them away. Look at the "Think about it" in Model.forward.
    """
    return logits[:,-1,:].argmax(dim = -1, keepdim = True)


# ---------------------------------------------------------------------------
# 4. generate_naive
# ---------------------------------------------------------------------------
def generate_naive(model, input_ids: torch.Tensor, max_new_tokens: int, eos_token_id=None, step_times=None) -> torch.Tensor:
    """
    Greedy generation with no cache: re-run the full sequence every step.

    Inputs
        model           any callable: model(ids (B, T)) -> logits (B, T, V)
        input_ids       (B, T) torch.long, the prompt
        max_new_tokens  generate at most this many tokens
        eos_token_id    if not None, stop as soon as EVERY sequence's newest
                        token equals it (keep that token in the output)
        step_times      if a list is passed, append the duration of each step
                        in SECONDS (one entry per generated token)
    Output
        (B, T + k) torch.long, the prompt followed by the k generated tokens
        (k = max_new_tokens, or fewer if eos stopped it)

    Steps for each new token
        1. logits = model(ids)                 # the FULL sequence, every time
        2. next_id = greedy_next_token(logits)
        3. ids = torch.cat([ids, next_id], dim=1)
        4. stop early if eos_token_id is set and every row of next_id is eos

    Requirements
    - Do not modify input_ids in place; build a new tensor.
    - Timing a step: if ids is on the GPU (ids.is_cuda), call
      torch.cuda.synchronize() before starting the clock and before stopping
      it, exactly like time_call in Stage 0. Use time.perf_counter().
      A step = steps 1-3 (forward + pick + append).
    - max_new_tokens = 0 returns the prompt unchanged.
    - Wrap the loop in torch.inference_mode().

    Think about it
        Step i passes T + i - 1 positions through all 30 layers. Which of the
        model's operations cost time proportional to T, and which to T^2?
    """
    ids = input_ids

    with torch.inference_mode():
        for _ in range(max_new_tokens):
            if step_times is not None:
                if ids.is_cuda:
                    torch.cuda.synchronize()
                start = time.perf_counter()

            logits = model(ids)
            next_id = greedy_next_token(logits)
            ids = torch.cat([ids,next_id], dim = 1)

            if step_times is not None:
                if ids.is_cuda:
                    torch.cuda.synchronize()
                step_times.append(time.perf_counter() - start)

            if eos_token_id is not None and bool((next_id == eos_token_id).all()):
                break

    return ids


# ---------------------------------------------------------------------------
# 5. fit_quadratic
# ---------------------------------------------------------------------------
def fit_quadratic(seq_lens, times):
    """
    Fit  time = c0 + c1 * T + c2 * T^2  by least squares.

    Inputs
        seq_lens  list or array of sequence lengths T
        times     list or array of measured times (same length)
    Output
        (c0, c1, c2) as a tuple of Python floats

    Requirements
    - Use numpy.polyfit with degree 2. Careful: polyfit returns the HIGHEST
      power first.
    - Raise ValueError if the inputs have different lengths or fewer than 3
      points (a quadratic has 3 unknowns).

    Example
        seq_lens = [1, 2, 3, 4],  times = [6, 11, 18, 27]   (= 3 + 2T + T^2)
        -> (3.0, 2.0, 1.0)   (up to floating-point error)

    Think about it
        c0 is the cost of a step that processes almost nothing. What did
        Stage 0 tell you that cost is made of?
    """
    x = np.asarray(seq_lens, dtype = float)
    y = np.asarray(times, dtype = float)

    if x.shape != y.shape or x.size < 3:
        raise ValueError("need at least 3 points, and seq_lens and times must have the same length")

    c2, c1, c0 = np.polyfit(x, y, 2)
    return float(c0), float(c1), float(c2)

 
