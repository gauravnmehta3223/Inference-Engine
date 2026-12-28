"""
Stage 7, part 1: drafters
=========================

Speculative decoding needs something that GUESSES the next few tokens
cheaply. The target model then checks all the guesses in ONE forward pass.
That's a drafter. Two kinds, with the same interface:

    reset(max_len)          prepare for a new generation
    propose(ids, k)         guess up to k tokens that follow `ids` (a list of ints)
    rollback(valid_len)     only the first `valid_len` tokens of ids are confirmed;
                            forget anything computed for later positions

ModelDrafter   a small model of the same family (same tokenizer), run greedily
NgramDrafter   no model at all: find the last few tokens earlier in the text and
               propose what followed them there ("prompt lookup decoding")

Functions to implement, in this order
-------------------------------------
 1. NgramDrafter.propose(ids, k)          Medium
 2. ModelDrafter.propose(ids, k)          Medium
 3. ModelDrafter.rollback(valid_len)      Easy

Tests:  python -m pytest tests/test_drafters.py -v
"""

import torch

from engine.cached import CachedModel
from engine.generate import greedy_next_token


# ---------------------------------------------------------------------------
# 1. NgramDrafter
# ---------------------------------------------------------------------------
class NgramDrafter:
    """Proposes the tokens that followed the most recent earlier copy of the text's ending."""

    def __init__(self, max_ngram: int = 3, min_ngram: int = 1):
        """Provided."""
        self.max_ngram = max_ngram
        self.min_ngram = min_ngram

    def reset(self, max_len: int) -> None:
        """Provided: nothing to prepare."""

    def rollback(self, valid_len: int) -> None:
        """Provided: nothing is cached."""

    def propose(self, ids, k: int):
        """
        Inputs
            ids  list of ints, the whole sequence so far
            k    how many tokens to propose at most
        Output
            a list of at most k ints (possibly empty)

        Steps
            for n = max_ngram down to min_ngram:
                skip if the sequence has n tokens or fewer
                pattern = the last n tokens of ids
                search BACKWARDS for an earlier position `start` where
                ids[start : start + n] == pattern, excluding the ending itself
                (so start goes from len(ids) - n - 1 down to 0)
                at the first match: return ids[start + n : start + n + k],
                if that's not empty
            nothing matched: return []

        Longer patterns are tried first because they're more specific; the most
        recent match is used because recent text is the best predictor.

        Examples (max_ngram = 3)
            ids = [5, 6, 7, 8, 9, 5, 6, 7],  k = 2  ->  [8, 9]    (3-gram [5, 6, 7] matched)
            ids = [1, 2, 3],                 k = 2  ->  []        (nothing repeats)
            k = 0                                   ->  []

        Think about it
            This drafter costs almost nothing. When will its guesses be right,
            and when will they be useless?
        """
        if k <= 0:
            return []

        length = len(ids)
        for n in range(self.max_ngram, self.min_ngram - 1, -1):
            if length <= n:
                continue
            pattern = ids[-n:]

            for start in range(length -n -1, -1, -1):
                if ids[start:start + n] == pattern:
                    cont = ids[start + n: start + n + k]
                    if cont:
                        return list(cont)

        return []


# ---------------------------------------------------------------------------
# 2-3. ModelDrafter
# ---------------------------------------------------------------------------
class ModelDrafter:
    """A small model that guesses greedily, with its own KV cache."""

    def __init__(self, model: CachedModel):
        """Provided."""
        self.model = model
        self.cache = None

    def reset(self, max_len: int) -> None:
        """Provided: a fresh cache for a new generation."""
        self.cache = self.model.new_cache(1, max_len)

    def propose(self, ids, k: int):
        """
        Guess k tokens with the draft model, greedily.

        The cache holds the first self.cache.length positions of ids that the
        draft model has already processed. Everything after that is new to it.

        Steps
            if k <= 0: return []
            new = ids[self.cache.length:]                      (always at least 1 token)
            logits = self.model.forward(tensor([new]), self.cache)
            tok = greedy pick; out = [tok]
            repeat k - 1 times:
                logits = self.model.forward(tensor([[tok]]), self.cache)
                tok = greedy pick; out.append(tok)
            return out   (a list of Python ints)

        Run under torch.inference_mode(), on the model's device.

        Note: the LAST proposed token is never fed back in, so after this the
        cache holds len(ids) + k - 1 positions.
        """
        if k <=0:
            return []

        device = self.model.device
        new = ids[self.cache.length:]
        out = []

        with torch.inference_mode():
            logits = self.model.forward(torch.tensor([new], dtype= torch.long, device= device), self.cache)
            tok = int(greedy_next_token(logits).item())
            out.append(tok)

            for _ in range(k -1):
                logits = self.model.forward(torch.tensor([[tok]], dtype= torch.long, device= device), self.cache)
                tok = int(greedy_next_token(logits).item())
                out.append(tok)

        return out

    def rollback(self, valid_len: int) -> None:
        """
        Only positions 0 .. valid_len - 1 are confirmed. If the cache holds
        more than that, truncate it to valid_len; if it holds fewer, leave it
        (the next propose catches up).

        Think about it
            When all k guesses are accepted, the cache holds FEWER positions
            than valid_len. Why, and what does the next propose feed in?
        """
        if self.cache.length > valid_len:
            self.cache.truncate(valid_len)
