"""
KV cache implementations.

KVCache        preallocated once at its maximum size, written in place (used by default)
ConcatKVCache  grows with torch.cat at every step (for comparison)

Both have the same interface: update(layer, k_new, v_new), advance(t), reset(), length, max_len.
"""

import torch

from engine.model import Config

# ---------------------------------------------------------------------------
# 1. kv_cache_bytes
# ---------------------------------------------------------------------------
def kv_cache_bytes(cfg: Config, batch: int, seq_len: int, dtype_bytes: int = 2) -> int:
    """
    How many bytes does a KV cache need for `batch` sequences of `seq_len`
    tokens each?

    For every layer, every sequence, every KV head and every position you
    store one key vector and one value vector of head_dim numbers.

    Requirements
    - Use cfg.num_hidden_layers, cfg.num_key_value_heads, cfg.head_dim.
    - Return an int.

    Examples (bf16, dtype_bytes = 2)
        SmolLM2-135M (30 layers, 3 KV heads, head_dim 64), batch 1, 1 token
            -> 2 * 30 * 3 * 64 * 2 = 23,040 bytes  (the 22.5 KB from Stage 0)
        Qwen2.5-0.5B (24 layers, 2 KV heads, head_dim 64), batch 1, 1 token
            -> 12,288 bytes

    Think about it
        SmolLM2's context limit is 8,192 tokens. How much memory does a full
        cache take for one sequence? For a batch of 64?
    """
    return 2 * cfg.num_hidden_layers * batch * cfg.num_key_value_heads * seq_len * cfg.head_dim * dtype_bytes


# ---------------------------------------------------------------------------
# 2. KVCache (preallocated)
# ---------------------------------------------------------------------------
class KVCache:
    """
    A KV cache whose memory is allocated ONCE, at its maximum size.

    Layout
        self.k, self.v   (n_layers, batch, n_kv_heads, max_len, head_dim)
        self.length      how many positions are filled (same for every layer)
        self.max_len

    How it is used during one forward pass over T new tokens:
        for each layer i:
            k_all, v_all = cache.update(i, k_new, v_new)   # k_new: (B, Hkv, T, D)
            ... attention with k_all, v_all ...
        cache.advance(T)                                   # once, after all layers

    Store the keys AFTER RoPE and BEFORE repeat_kv (only the Hkv real heads).
    """

    def __init__(self, n_layers, batch, n_kv_heads, max_len, head_dim, device="cpu", dtype=torch.float32):
        """
        Allocate self.k and self.v with torch.zeros in the layout above, on
        `device` with `dtype`. Set self.length = 0 and self.max_len = max_len.
        """
        shape = (n_layers, batch, n_kv_heads,max_len, head_dim)
        self.k = torch.zeros(shape, device = device, dtype = dtype)
        self.v = torch.zeros(shape, device = device, dtype = dtype)
        self.length = 0
        self.max_len = max_len
    

    def update(self, layer: int, k_new: torch.Tensor, v_new: torch.Tensor):
        """
        Write this layer's new keys/values and return everything cached so far.

        Inputs
            k_new, v_new  (B, Hkv, T, D)   for positions length .. length + T - 1
        Output
            (k_all, v_all), each (B, Hkv, length + T, D)

        Requirements
        - Write into self.k[layer] / self.v[layer] at positions
          [self.length : self.length + T] (an in-place slice assignment).
        - Return slices of self.k[layer] / self.v[layer] covering
          [0 : self.length + T]. Slices are views: no copy.
        - Do NOT change self.length here (every layer writes to the same
          positions; advance() moves forward once per forward pass).
        - Raise ValueError if self.length + T > self.max_len.

        Think about it
            Why must every layer write to the SAME positions in one forward
            pass, and what would go wrong if update() advanced the length?
        """
        t = k_new.shape[2]
        end = self.length + t
        if end > self.max_len:
            raise ValueError(f"KV cache overflow: {end} > max_len {self.max_len}")

        self.k[layer,:,:,self.length:end] = k_new
        self.v[layer,:,:,self.length:end] = v_new

        return self.k[layer,:,:,:end] , self.v[layer,:,:,:end]
    

    def advance(self, t: int) -> None:
        """Move self.length forward by t. Raise ValueError if it would pass max_len."""
        if self.length + t > self.max_len:
            raise ValueError(f"KV cache overflow: {self.length + t} > max_len {self.max_len}")
        self.length += t


    def reset(self) -> None:
        """Forget everything: set self.length back to 0. (No need to clear the memory. Why?)"""
        self.length = 0

    @property
    def nbytes(self) -> int:
        return self.k.numel() * self.k.element_size() * 2


    def truncate(self, length: int) -> None:
        """
        Roll the cache back: keep only the first `length` positions.

        Speculative decoding writes keys and values for draft tokens that may
        then be rejected. Rolling back is just moving `length` down: the
        rejected positions stay in memory but are never read, and the next
        write overwrites them (the same reason reset() doesn't clear memory).

        Raise ValueError if length is negative or larger than self.length.
        """
        if length < 0 or length > self.length:
            raise ValueError(f"cannot truncate a cache of length {self.length} to {length}")
        self.length = length        


class ConcatKVCache:
    """
    Provided, for comparison: a cache that grows with torch.cat at every step.
    Same interface as KVCache. Simpler, but every update allocates a new,
    slightly larger tensor per layer, which is exactly what made PyTorch's
    memory cache grow without limit in Stage 2.
    """

    def __init__(self, n_layers, batch, n_kv_heads, max_len, head_dim, device="cpu", dtype=torch.float32):
        self.k = [None] * n_layers
        self.v = [None] * n_layers
        self.length = 0
        self.max_len = max_len

    def update(self, layer, k_new, v_new):
        if self.length + k_new.shape[2] > self.max_len:
            raise ValueError("KV cache overflow")
        if self.k[layer] is None:
            self.k[layer], self.v[layer] = k_new, v_new
        else:
            self.k[layer] = torch.cat([self.k[layer], k_new], dim=2)
            self.v[layer] = torch.cat([self.v[layer], v_new], dim=2)
        return self.k[layer], self.v[layer]

    def advance(self, t):
        self.length += t

    def reset(self):
        self.k = [None] * len(self.k)
        self.v = [None] * len(self.v)
        self.length = 0

    @property
    def nbytes(self):
        return sum(t.numel() * t.element_size() for t in self.k + self.v if t is not None)



# ---------------------------------------------------------------------------
# SlotKVCache (Stage 5)
# ---------------------------------------------------------------------------
class SlotKVCache:
    """
    A preallocated cache with one row ("slot") per running request, where
    every slot has its OWN length.

        self.k, self.v   (n_layers, n_slots, n_kv_heads, max_len, head_dim)
        self.lengths     (n_slots,) torch.long on the device: filled positions per slot
        self.max_len

    """

    def __init__(self, n_layers, n_slots, n_kv_heads, max_len, head_dim, device="cpu", dtype=torch.float32):
        """Provided."""
        shape = (n_layers, n_slots, n_kv_heads, max_len, head_dim)
        self.k = torch.zeros(shape, device=device, dtype=dtype)
        self.v = torch.zeros(shape, device=device, dtype=dtype)
        self.lengths = torch.zeros(n_slots, dtype=torch.long, device=device)
        self.n_slots = n_slots
        self.max_len = max_len

    def write_prompt(self, slot: int, k: torch.Tensor, v: torch.Tensor) -> None:
        """
        Copy a whole prompt's keys/values (ALL layers) into one slot and set
        that slot's length.

        Inputs
            k, v  (n_layers, n_kv_heads, P, head_dim)  the prompt's cached K/V
        Effect
            self.k[:, slot, :, :P] = k   (same for v);  self.lengths[slot] = P
        Raise ValueError if P > max_len.
        """
        p = k.shape[2]
        if p > self.max_len:
            raise ValueError("prompt longer than the slot cache")

        self.k[:, slot, :, :p] = k
        self.v[:, slot, :, :p] = v
        self.lengths[slot] = p

    def write_decode(self, layer: int, positions: torch.Tensor, k_new: torch.Tensor, v_new: torch.Tensor):
        """
        Write ONE new token per slot, each at its own position, and return the
        whole cache for this layer.

        Inputs
            positions     (n_slots,) long: where each slot's new token goes
            k_new, v_new  (n_slots, n_kv_heads, 1, head_dim)
        Output
            (self.k[layer], self.v[layer]), each (n_slots, n_kv_heads, max_len, head_dim)

        Use advanced indexing with one index per slot:
            rows = torch.arange(n_slots, device=...)
            self.k[layer, rows, :, positions] = k_new[:, :, 0]
        (rows and positions pair up: slot s writes at positions[s].)
        Does NOT change self.lengths: the caller advances the active slots.
        """
        rows = torch.arange(self.n_slots,device = positions.device)
        self.k[layer, rows, :, positions] = k_new[:, :, 0]
        self.v[layer, rows, :, positions] = v_new[:, :, 0]
        return self.k[layer], self.v[layer]

class SlotDecodeView:
    """Lets attention_block_batched write one token per slot through the usual update() call."""

    def __init__(self, cache, positions):
        self.cache = cache
        self.positions = positions

    def update(self, layer, k_new, v_new):
        return self.cache.write_decode(layer, self.positions, k_new, v_new)