"""
Stage 7, part 2: speculative decoding
=====================================

A drafter guesses k tokens; the target model checks all of them in ONE
forward pass over k + 1 tokens. With greedy decoding the result is exactly
what the target alone would produce, but several tokens can come out of a
single target step.

One iteration, with the confirmed sequence ids (its last token not yet
processed by the target):

    draft  = drafter.propose(ids, k)                       d1 .. dk
    logits = target.forward([last, d1 .. dk], last_only=False)
    preds  = argmax at each of the k + 1 positions          p0 .. pk
             (p_i is what the target says follows last, d1 .. di)
    accept d1 .. dn while d_{i+1} == p_i;   then also take p_n
    -> n + 1 new tokens from one target forward

The target's cache now holds positions for d_{n+1} .. dk too, which were
rejected: truncate it. The drafter rolls back the same way.

Functions to implement
----------------------
 1. verify_greedy(logits, draft)                                   Easy
 2. generate_speculative(target, drafter, input_ids, max_new_tokens, k, ...)   Hard

Tests:  python -m pytest tests/test_speculative.py -v
Experiment:  python -m benchmarks.stage7_speculative
"""

import torch

from engine.cached import CachedModel


# ---------------------------------------------------------------------------
# 1. verify_greedy
# ---------------------------------------------------------------------------
def verify_greedy(logits: torch.Tensor, draft):
    """
    Decide how many draft tokens the target agrees with.

    Inputs
        logits  (len(draft) + 1, V)  the target's logits at [last, d1 .. dk]
        draft   list of k ints (k may be 0)
    Output
        (n, next_token): n = how many draft tokens were accepted (0 .. k),
        next_token = the target's own token at position n, as a Python int

    preds = argmax of each row. Accept while draft[i] == preds[i]; stop at the
    first mismatch. next_token = preds[n] (a correction after a mismatch, or a
    free extra token when everything was accepted).

    Examples (preds = [4, 7, 2])
        draft = [4, 7]  ->  (2, 2)
        draft = [4, 9]  ->  (1, 7)
        draft = [5, 7]  ->  (0, 4)     (a later match doesn't count)
        draft = []      ->  (0, 4)     (just a normal decode step)
    """
    preds = logits.argmax(dim = -1).tolist()
    n = 0

    while n < len(draft) and draft[n] == preds[n]:
        n += 1

    return n, int(preds[n])


# ---------------------------------------------------------------------------
# 2. generate_speculative
# ---------------------------------------------------------------------------
def generate_speculative(target: CachedModel, drafter, input_ids: torch.Tensor, max_new_tokens: int,
                         k: int = 4, eos_token_id=None, stats=None) -> torch.Tensor:
    """
    Greedy speculative decoding, batch size 1.

    Inputs
        target          your CachedModel (the big model)
        drafter         a ModelDrafter or NgramDrafter
        input_ids       (1, T) long
        max_new_tokens  generate exactly this many (fewer only if eos)
        k               how many tokens to draft per step
        eos_token_id    stop after the first eos (keep it)
        stats           if a dict is passed, fill it with
                        "target_forwards"  forward passes of the target (prefill included)
                        "proposed"         draft tokens proposed in total
                        "accepted"         draft tokens accepted in total
    Output
        (1, T + n) long, exactly what generate_cached(target, ...) returns

    Steps
        ids = input_ids[0].tolist();  T = len(ids)
        cache = target.new_cache(1, T + max_new_tokens + k + 1)
        drafter.reset(T + max_new_tokens + k + 1)

        prefill: logits = target.forward(input_ids, cache); append the greedy
        token to ids  (the target has now processed every position but the last)

        while fewer than max_new_tokens tokens were generated (and no eos):
            B = len(ids)
            remaining = max_new_tokens - generated
            draft = drafter.propose(ids, min(k, remaining - 1))
                    (one token is always added on top of the accepted ones,
                     so never draft more than remaining - 1)
            logits = target.forward(tensor([[ids[-1]] + draft]), cache, last_only=False)
            n, nxt = verify_greedy(logits[0], draft)
            cache.truncate(B + n)          (keep last, d1 .. dn)
            drafter.rollback(B + n)
            append draft[:n] + [nxt] to ids, one at a time, stopping right
            after an eos

        return a (1, len(ids)) long tensor on input_ids' device

    Run under torch.inference_mode(). max_new_tokens = 0 returns input_ids.

    Think about it
        Each iteration costs one draft proposal plus one target forward over
        k + 1 tokens. On this GPU, what does a forward over k + 1 tokens cost
        compared with a forward over 1? And what does the draft model cost?
    """
    if max_new_tokens == 0:
        return input_ids

    device = target.device
    ids = input_ids[0].tolist()
    t = len(ids)
    max_len = t + max_new_tokens + k + 1
    cache = target.new_cache(1, max_len)
    drafter.reset(max_len)
    counts = {"target_forwards": 0, "proposed": 0, "accepted": 0}

    with torch.inference_mode():
        # 1. Prefill: process the prompt, get the first token
        logits = target.forward(input_ids.to(device), cache)
        counts["target_forwards"] += 1
        tok = int(logits[0, -1].argmax().item())
        ids.append(tok)
        generated = 1
        done = eos_token_id is not None and tok == eos_token_id

        # 2. Draft, verify, accept
        while generated < max_new_tokens and not done:
            b = len(ids)
            remaining = max_new_tokens - generated

            draft = drafter.propose(ids, min(k, remaining - 1))
            inp = torch.tensor([[ids[-1]] + draft], dtype=torch.long, device=device)
            logits = target.forward(inp, cache, last_only=False)
            counts["target_forwards"] += 1

            n, nxt = verify_greedy(logits[0], draft)
            counts["proposed"] += len(draft)
            counts["accepted"] += n

            # 3. Roll back what was rejected
            cache.truncate(b + n)
            drafter.rollback(b + n)

            # 4. Keep the accepted tokens and the target's own token
            for tok in draft[:n] + [nxt]:
                ids.append(tok)
                generated += 1
                if eos_token_id is not None and tok == eos_token_id:
                    done = True
                    break

    if stats is not None:
        stats.update(counts)
    return torch.tensor([ids], dtype=torch.long, device=input_ids.device)