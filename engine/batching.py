"""
Stage 5, part 2: batching
=========================

The batching logic: preparing padded batches, the static-batching generation
loop, and the continuous-batching scheduler. The model computation is in
engine/batched_model.py and the slot cache in engine/kv_cache.py.

Part A: static batching
    Pad prompts on the LEFT so every sequence's newest token is in the same
    column and one shared cache length still works. The whole batch runs until
    its longest request finishes.

Part B: continuous batching
    A fixed number of slots. When a request finishes, a waiting request takes
    over its slot at the next step. Every slot has its own length. This is the
    core idea of vLLM and TGI.

Functions to implement, in this order
-------------------------------------
Part A
 1. left_pad(seqs, pad_id)                                 Easy
 2. position_ids_from_mask(mask)                           Easy
 3. generate_batched(model, prompts, max_new_tokens, ...)  Medium
Part B
 4. ContinuousBatcher._prefill_into_slot(slot, prompt)     Medium
 5. ContinuousBatcher.run(requests)                        Hard

Everything is greedy, so outputs are checked exactly: every request must
produce the same tokens as generate_cached on its own.

Tests:  python -m pytest tests/test_batching.py -v
Experiment:  python -m benchmarks.stage5_batching
"""

import time
from collections import deque

import torch

from engine.batched_model import BatchedModel, decode_step_slots
from engine.cached import CachedModel
from engine.generate import greedy_next_token
from engine.kv_cache import KVCache, SlotKVCache


# ---------------------------------------------------------------------------
# 1. left_pad
# ---------------------------------------------------------------------------
def left_pad(seqs, pad_id: int, device="cpu"):
    """
    Pad token-id lists on the LEFT to a common length.

    Input   seqs: list of B lists of ints (each at least 1 token)
    Output  (input_ids, mask)
            input_ids  (B, T) torch.long, T = the longest sequence
            mask       (B, T) torch.bool, True for real tokens, False for padding

    Example
        seqs = [[5, 6, 7], [8]], pad_id = 0
        input_ids = [[5, 6, 7], [0, 0, 8]]
        mask      = [[True, True, True], [False, False, True]]

    Think about it
        Why LEFT padding? With right padding, where would each sequence's next
        token go, and could all sequences still share one cache length?
    """
    t = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), t), pad_id, dtype = torch.long)
    mask = torch.zeros((len(seqs), t), dtype = torch.bool)

    for i, s in enumerate(seqs):
        ids[i, t - len(s):] = torch.tensor(s, dtype = torch.long)
        mask[i, t - len(s):] = True

    return ids.to(device) , mask.to(device)


# ---------------------------------------------------------------------------
# 2. position_ids_from_mask
# ---------------------------------------------------------------------------
def position_ids_from_mask(mask: torch.Tensor) -> torch.Tensor:
    """
    RoPE positions for left-padded sequences: each sequence's first REAL token
    is position 0. Padding positions get 0 (their value doesn't matter, they
    are never attended to).

    Input   mask (B, T) bool
    Output  (B, T) torch.long

    Example
        mask = [[T, T, T], [F, F, T]]  ->  [[0, 1, 2], [0, 0, 0]]
        mask = [[F, T, T]]             ->  [[0, 0, 1]]

    Hint: cumulative sum of the mask, minus 1, clamped at 0.
    """
    return (mask.long().cumsum(dim = -1) - 1).clamp(min = 0)


# ---------------------------------------------------------------------------
# 3. generate_batched
# ---------------------------------------------------------------------------
def generate_batched(model: BatchedModel, prompts, max_new_tokens, pad_id: int, eos_token_id=None, step_times=None):
    """
    Static batching, greedy.

    Inputs
        prompts         list of B lists of token ids (different lengths allowed)
        max_new_tokens  an int (same for all) or a list of B ints (one per request)
        pad_id          token id used for padding
        eos_token_id    a sequence stops at its first eos (kept in its output)
        step_times      as before: one entry per batched step
    Output
        list of B lists: the NEW tokens of each request (prompt not included),
        each at most its own max_new_tokens long

    Steps
        1. input_ids, mask = left_pad(prompts, pad_id, device=model.device)
           limits = per-request max_new_tokens; n_steps = max(limits)
        2. cache = model.new_cache(B, T + n_steps)
           key_real = mask; pos = position_ids_from_mask(mask)
        3. step 1: logits = model.forward(input_ids, cache, key_real, pos)
           later steps: model.forward(next_id, cache, key_real, pos)
           where, before each later step,
               pos      = pos[:, -1:] + 1            (each sequence's next position)
               key_real = cat(key_real, a column of True)
        4. after each step: next_id = greedy_next_token(logits); for every
           request that isn't finished, append its token; a request is
           finished once it has `limit` tokens or just produced eos
        5. stop when every request is finished

    The whole batch keeps stepping until the LAST request is finished; the
    finished rows still compute (that's the waste continuous batching removes).

    Requirement: each request's output must equal generate_cached on that
    prompt alone (float32), truncated to its limit / eos.
    """
    b = len(prompts)
    limits = list(max_new_tokens) if isinstance(max_new_tokens, (list, tuple)) else [max_new_tokens] * b
    outs = [[] for _ in range(b)]
    if max(limits) == 0:
        return outs 

    input_ids, mask = left_pad(prompts, pad_id, device=model.device)
    t = input_ids.shape[1]
    n_steps = max(limits)

    cache = model.new_cache(b, t + n_steps)
    key_real = mask
    pos = position_ids_from_mask(mask)

    done = [lim == 0 for lim in limits]
    next_input = input_ids

    with torch.inference_mode():
        for _ in range(n_steps):
            if step_times is not None:
                if input_ids.is_cuda:
                    torch.cuda.synchronize()
                start = time.perf_counter()

            logits = model.forward(next_input, cache, key_real, pos)
            next_id = greedy_next_token(logits)

            if step_times is not None:
                if input_ids.is_cuda:
                    torch.cuda.synchronize()
                step_times.append(time.perf_counter() - start)

            for i, tok in enumerate(next_id[:,0].tolist()):
                if done[i]:
                    continue
                outs[i].append(tok)
                if len(outs[i]) >= limits[i] or (eos_token_id is not None and tok == eos_token_id):
                    done[i] = True

            if all(done):
                break

            next_input = next_id
            pos = pos[:,-1:] + 1
            key_real = torch.cat([key_real, torch.ones(b,1,dtype = torch.bool, device = key_real.device)], dim = 1)

        return outs
            

            


# ---------------------------------------------------------------------------
# 4-5. ContinuousBatcher
# ---------------------------------------------------------------------------
class ContinuousBatcher:
    """
    Runs many requests through a fixed number of slots, greedily.

    Each request is (prompt: list[int], max_new_tokens: int).
    """

    def __init__(self, model: CachedModel, n_slots: int, max_len: int):
        """Provided."""
        self.model = model
        self.n_slots = n_slots
        self.cache = SlotKVCache(
            model.cfg.num_hidden_layers, n_slots, model.cfg.num_key_value_heads, max_len,
            model.cfg.head_dim, device=model.device, dtype=model.dtype,
        )
        self.key_positions = torch.arange(max_len, device=model.device)
        self.decode_steps = 0          # batched decode steps run by the last run()
        self.finish_step = []          # finish_step[r]: value of decode_steps when request r finished

    def _prefill_into_slot(self, slot: int, prompt) -> int:
        """
        Process one prompt on its own and move its K/V into a slot.

        Steps
            1. ids = tensor([prompt]) on the model's device              (1, P)
            2. tmp = KVCache(<layers>, 1, <kv heads>, P, <head_dim>, device, dtype)
               logits = self.model.forward(ids, tmp)    (the Stage 3 path)
            3. self.cache.write_prompt(slot, tmp.k[:, 0], tmp.v[:, 0])
            4. return the greedy first token as a Python int

        Raise ValueError if the prompt is longer than the slot cache.
        """
        p = len(prompt)
        if p > self.cache.max_len:
            raise ValueError("prompt longer than the slot cache")

        cfg = self.model.cfg

        ids = torch.tensor([prompt], dtype = torch.long, device = self.model.device)

        tmp = KVCache(cfg.num_hidden_layers, 1, cfg.num_key_value_heads, p, cfg.head_dim, device = self.model.device, dtype = self.model.dtype)

        with torch.inference_mode():
            logits = self.model.forward(ids, tmp)

        self.cache.write_prompt(slot, tmp.k[:, 0], tmp.v[:, 0])

        return int(greedy_next_token(logits).item())



    def run(self, requests, eos_token_id=None):
        """
        Serve every request; return the new tokens of each, in request order.

        Bookkeeping (Python lists are fine)
            waiting      deque of request indices not started yet
            slot_req     slot_req[s] = the request running in slot s, or None
            outputs      outputs[r] = tokens generated so far for request r
            last         (S, 1) long tensor: each slot's newest token (input of
                         the next decode step)

        Loop until nothing is waiting and no slot is busy:
            1. ADMIT: for every free slot, while requests are waiting:
                   r = next waiting request
                   first = self._prefill_into_slot(s, prompt of r)
                   outputs[r].append(first); last[s] = first; slot_req[s] = r
                   if r is already finished (limit reached or eos): free the slot
            2. if no slot is busy: continue (go admit more)
            3. DECODE one step for all slots:
                   active = a (S,) bool tensor, True for busy slots
                   positions = where(active, self.cache.lengths, 0)
                   logits = decode_step_slots(model, last, positions, self.cache, self.key_positions)
                   next_ids = greedy_next_token(logits)              (S, 1)
                   self.cache.lengths += active (busy slots advance by 1)
                   self.decode_steps += 1
            4. RETIRE: for each busy slot s with request r:
                   append next_ids[s] to outputs[r]; last[s] = next_ids[s]
                   if r has max_new_tokens tokens or just produced eos:
                       self.finish_step[r] = self.decode_steps; free the slot

        Also: reset self.decode_steps = 0 and self.finish_step = [0] * len(requests)
        at the start; a request finished during ADMIT gets finish_step = the
        current decode_steps. Raise ValueError if any prompt + max_new_tokens
        exceeds the cache's max_len. Wrap the loop in torch.inference_mode().

        Requirement: each request's output equals generate_cached on its own.
        """
        for prompt, n in requests:
            if len(prompt) + n > self.cache.max_len:
                raise ValueError("prompt + max_new_tokens exceed the slot cache")

        s_n = self.n_slots
        device = self.model.device

        waiting = deque(i for i, (_, n) in enumerate(requests) if n > 0)
        outputs = [[] for _ in requests]
        slot_req = [None] * s_n
        last = torch.zeros(s_n, 1, dtype=torch.long, device=device)

        self.decode_steps = 0
        self.finish_step = [0] * len(requests)

        def finished(r, tok):
            return len(outputs[r]) >= requests[r][1] or (eos_token_id is not None and tok == eos_token_id)

        with torch.inference_mode():
            while waiting or any(r is not None for r in slot_req):

                # 1. ADMIT: fill free slots with waiting requests
                for s in range(s_n):
                    if slot_req[s] is None and waiting:
                        r = waiting.popleft()
                        first = self._prefill_into_slot(s, requests[r][0])
                        outputs[r].append(first)
                        last[s, 0] = first
                        slot_req[s] = r
                        if finished(r, first):
                            self.finish_step[r] = self.decode_steps
                            slot_req[s] = None

                # 2. Nothing running? Go back and admit more
                if all(r is None for r in slot_req):
                    continue

                # 3. DECODE: one step for every slot at once
                active = torch.tensor([r is not None for r in slot_req], device=device)
                positions = torch.where(active, self.cache.lengths, torch.zeros_like(self.cache.lengths))
                logits = decode_step_slots(self.model, last, positions, self.cache, self.key_positions)
                next_ids = greedy_next_token(logits)
                self.cache.lengths += active.long()
                self.decode_steps += 1

                # 4. RETIRE: record tokens, free finished slots
                toks = next_ids[:, 0].tolist()
                for s in range(s_n):
                    r = slot_req[s]
                    if r is None:
                        continue
                    outputs[r].append(toks[s])
                    last[s, 0] = toks[s]
                    if finished(r, toks[s]):
                        self.finish_step[r] = self.decode_steps
                        slot_req[s] = None

        return outputs