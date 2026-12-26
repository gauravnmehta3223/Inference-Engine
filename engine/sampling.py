"""
Stage 4: Sampling
=================

Problem
-------
Greedy decoding always picks the single most likely token, which is why the
model keeps repeating itself ("16-bit, 16-bit, ..."). Sampling picks the next
token AT RANDOM from the model's probability distribution, after reshaping
that distribution with four standard controls:

    repetition penalty   make tokens that already appeared less likely
    temperature          sharpen (< 1) or flatten (> 1) the distribution
    top-k                keep only the k most likely tokens
    top-p (nucleus)      keep the smallest set of tokens whose probability adds up to p

They are applied in that order, then one token is drawn.

Unlike earlier stages, the output is random by design, so there's no
reference to match exactly. Instead the tests check each transformation
directly, check reproducibility with a fixed seed, and check that the
sampled frequencies match the intended distribution.

All the filter functions work on logits of shape (B, V): one row per
sequence, the scores for the next token. They return NEW tensors and never
modify their input.

Functions to implement, in this order
-------------------------------------
 1. apply_temperature(logits, temperature)               Easy
 2. top_k_filter(logits, k)                              Easy
 3. top_p_filter(logits, p)                              Medium
 4. apply_repetition_penalty(logits, ids, penalty)       Medium
 5. sample_next_token(logits, params, ids, generator)    Medium
 6. generate_sampled(model, input_ids, max_new_tokens, params, ...)   Medium

Provided: SamplingParams.

Run the tests (CPU is fine):
    python -m pytest tests/test_sampling.py -v
Run the experiment:
    python -m benchmarks.stage4_sampling
"""

import time
from dataclasses import dataclass

import torch

from engine.cached import CachedModel


# ---------------------------------------------------------------------------
# Provided
# ---------------------------------------------------------------------------
@dataclass
class SamplingParams:
    """
    temperature          0 means greedy; otherwise > 0
    top_k                0 means off; otherwise keep the k most likely tokens
    top_p                1.0 means off; otherwise in (0, 1]
    repetition_penalty   1.0 means off; > 1 discourages repeats
    """
    temperature: float = 1.0
    top_k: int = 0
    top_p: float = 1.0
    repetition_penalty: float = 1.0

    def __post_init__(self):
        if self.temperature < 0:
            raise ValueError("temperature must be >= 0")
        if self.top_k < 0:
            raise ValueError("top_k must be >= 0")
        if not 0 < self.top_p <= 1:
            raise ValueError("top_p must be in (0, 1]")
        if self.repetition_penalty <= 0:
            raise ValueError("repetition_penalty must be > 0")


# ---------------------------------------------------------------------------
# 1. apply_temperature
# ---------------------------------------------------------------------------
def apply_temperature(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """
    Divide every logit by the temperature.

    Input   logits (B, V);  temperature > 0
    Output  (B, V)

    Requirements
    - Raise ValueError if temperature <= 0 (temperature 0 is handled as
      greedy decoding in sample_next_token, never here).
    - Return a new tensor; don't modify logits.

    Example
        logits [2, 1, 0], temperature 0.5  ->  [4, 2, 0]
        logits [2, 1, 0], temperature 2    ->  [1, 0.5, 0]

    Think about it
        softmax([4, 2, 0]) vs. softmax([1, 0.5, 0]): which is more peaked?
        What happens to the distribution as temperature -> 0, and as it -> infinity?
    """
    if temperature <= 0:
        raise ValueError("temperature must be greater than 0")
    return logits / temperature


# ---------------------------------------------------------------------------
# 2. top_k_filter
# ---------------------------------------------------------------------------
def top_k_filter(logits: torch.Tensor, k: int) -> torch.Tensor:
    """
    Keep the k highest logits in each row; set every other logit to -inf.

    Input   logits (B, V);  k
    Output  (B, V)

    Requirements
    - If k <= 0 or k >= V, return the logits unchanged (as a new tensor or
      the same values).
    - Keep every token whose logit is >= the k-th largest logit in its row.
      (So with ties at the k-th place, slightly more than k can survive.
      That's what Hugging Face does too.)
    - Each row is filtered independently.
    - Look at torch.topk and masked_fill.

    Example
        logits [1, 5, 3, 4], k = 2  ->  [-inf, 5, -inf, 4]

    Think about it
        Why -inf and not 0? What does softmax turn -inf into?
    """
    v = logits.shape[-1]
    if k <= 0 or k >= v:
        return logits.clone()

    kth = torch.topk(logits, k, dim = -1).values[...,-1:]
    return logits.masked_fill(logits < kth, float("-inf"))


# ---------------------------------------------------------------------------
# 3. top_p_filter
# ---------------------------------------------------------------------------
def top_p_filter(logits: torch.Tensor, p: float) -> torch.Tensor:
    """
    Nucleus filtering: keep the smallest set of most-likely tokens whose total
    probability is at least p; set the rest to -inf.

    Input   logits (B, V);  0 < p <= 1
    Output  (B, V), in the ORIGINAL token order

    Steps
        1. Sort each row's logits in descending order (keep the indices).
        2. probs = softmax of the sorted logits (in float32); cum = cumsum.
        3. A token is REMOVED if the probability of all the tokens ranked
           above it is already >= p, i.e. (cum - probs) >= p.
        4. Never remove the top token.
        5. Map the removal mask back to the original order (scatter with the
           sort indices), then masked_fill with -inf.

    Requirements
    - If p >= 1, return the logits unchanged.
    - Each row independently.

    Example
        probabilities [0.10, 0.50, 0.05, 0.35]  (sorted: 0.50, 0.35, 0.10, 0.05)
        p = 0.6 -> keep the 0.50 and 0.35 tokens (0.50 alone is < 0.6)
        p = 0.9 -> keep 0.50, 0.35 and 0.10 (0.85 is < 0.9)

    Think about it
        top-k always keeps k tokens. When the model is very sure, how many
        tokens does top-p keep? And when it's very unsure?
    """
    if p >= 1.0:
        return logits.clone()

    sorted_logits, sorted_idx = torch.sort(logits,dim = -1, descending=True)

    probs = torch.softmax(sorted_logits.float(), dim = -1)
    cum = probs.cumsum(dim = -1)

    remove_sorted = (cum - probs) >= p

    remove_sorted[..., 0] = False

    remove = torch.zeros_like(remove_sorted).scatter(-1, sorted_idx, remove_sorted)
    return logits.masked_fill(remove, float("-inf"))


# ---------------------------------------------------------------------------
# 4. apply_repetition_penalty
# ---------------------------------------------------------------------------
def apply_repetition_penalty(logits: torch.Tensor, ids: torch.Tensor, penalty: float) -> torch.Tensor:
    """
    Make every token that already appears in `ids` less likely.

    Inputs
        logits   (B, V)
        ids      (B, T)  torch.long, the tokens so far (prompt + generated)
        penalty  > 0; 1.0 means no change
    Output
        (B, V)

    For each row b and each token id that appears in ids[b]:
        if its logit > 0:  logit = logit / penalty
        else:              logit = logit * penalty
    (Dividing a positive logit or multiplying a negative one both push it
    down when penalty > 1.)

    Requirements
    - A token that appears several times is penalized ONCE.
    - Each row only uses its own ids.
    - Don't modify the input. Look at torch.gather, torch.where and
      Tensor.scatter (gather the affected logits, change them, scatter back).

    Example
        logits [2.0, -1.0, 0.5], ids [0, 1, 1], penalty 2
        -> [1.0, -2.0, 0.5]     (token 2 never appeared: unchanged)

    Think about it
        Why not just subtract a constant from repeated tokens' logits? What
        would that do to a token with logit 20 versus one with logit 0.1?
    """
    if penalty == 1.0:
        return logits.clone()

    score = torch.gather(logits, 1, ids)

    score = torch.where(score > 0, score / penalty, score * penalty)

    return logits.scatter(1, ids, score)


# ---------------------------------------------------------------------------
# 5. sample_next_token
# ---------------------------------------------------------------------------
def sample_next_token(logits: torch.Tensor, params: SamplingParams, ids=None, generator=None) -> torch.Tensor:
    """
    Pick the next token for every sequence.

    Inputs
        logits     (B, T, V)  model output; use only the LAST position
        params     a SamplingParams
        ids        (B, T')    tokens so far, needed only if repetition_penalty != 1
        generator  an optional torch.Generator, for reproducible sampling
    Output
        (B, 1) torch.long

    Steps
        1. x = logits[:, -1, :].float()               (float32 for the maths)
        2. repetition penalty (if != 1.0)
        3. if temperature == 0: return the argmax     (greedy, after the penalty)
        4. temperature, then top-k, then top-p
        5. probs = softmax(x); draw one token per row with
           torch.multinomial(probs, num_samples=1, generator=generator)

    Requirements
    - Output shape (B, 1), dtype torch.long, like greedy_next_token.
    - With the same generator seed, the same inputs give the same tokens.

    Think about it
        Why does the order matter? What would go wrong if top-k ran BEFORE the
        repetition penalty?
    """
    x = logits[:, -1, :].float()

    if params.repetition_penalty != 1.0:
        if ids is None:
            raise ValueError("ids must be provided when repetition_penalty != 1.0")
        x = apply_repetition_penalty(x, ids, params.repetition_penalty )

    if params.temperature == 0:
        return x.argmax(dim = -1, keepdim = True)

    x = apply_temperature(x, params.temperature)
    x = top_k_filter(x, params.top_k)
    x = top_p_filter(x, params.top_p)

    probs = torch.softmax(x, dim = -1)

    return torch.multinomial(probs, num_samples = 1, generator = generator)


# ---------------------------------------------------------------------------
# 6. generate_sampled
# ---------------------------------------------------------------------------
def generate_sampled(model: CachedModel, input_ids: torch.Tensor, max_new_tokens: int, params: SamplingParams,
                     eos_token_id=None, generator=None, step_times=None) -> torch.Tensor:
    """
    generate_cached from Stage 3, with sample_next_token instead of
    greedy_next_token.

    Steps
        cache = model.new_cache(B, T + max_new_tokens)
        step 1: logits = model.forward(input_ids, cache)
        later steps: logits = model.forward(<newest token>, cache)
        next_id = sample_next_token(logits, params, ids=<all tokens so far>, generator=generator)
        append; eos check and step_times exactly as in generate_cached

    Requirements
    - Pass the FULL sequence so far (prompt + generated) as ids, so the
      repetition penalty sees every earlier token.
    - With temperature = 0 and repetition_penalty = 1 the output must be
      identical to generate_cached.
    - max_new_tokens = 0 returns the prompt unchanged.

    Think about it
        Sampling sorts 49,152 logits at every step for top-p. Your GPU is
        launch-bound. Will sampling make TPOT noticeably slower?
    """
    b, t = input_ids.shape
    ids = input_ids
    if max_new_tokens == 0:
        return ids

    cache = model.new_cache(b, t + max_new_tokens)
    next_input = input_ids

    with torch.inference_mode():
        for _ in range(max_new_tokens):
            if step_times is not None:
                if ids.is_cuda:
                    torch.cuda.synchronize()
                start = time.perf_counter()

            logits = model.forward(next_input, cache)
            next_id = sample_next_token(logits, params, ids = ids, generator= generator)
            ids = torch.cat([ids, next_id], dim = 1)
            next_input = next_id

            if step_times is not None:
                if ids.is_cuda:
                    torch.cuda.synchronize()
                step_times.append(time.perf_counter() - start)

            if eos_token_id is not None and bool((next_id == eos_token_id).all()):
                break

    return ids

