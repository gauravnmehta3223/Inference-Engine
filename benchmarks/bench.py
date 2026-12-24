"""
Stage 0: Benchmark Harness
==========================

Problem
-------
Before optimizing an inference engine you need a ruler you can trust.
Implement the four functions marked TODO. Everything else (loading the
model, building the generate calls, printing, saving results) is done
for you in the template code below them.

You will measure Hugging Face's `model.generate()` on SmolLM2-135M.
This becomes the baseline that every later stage is compared against.

Functions to implement
----------------------
1. time_call(fn, use_cuda)            -> float   (seconds)
2. benchmark(fn, warmup, repeats, use_cuda) -> float   (median seconds)
3. compute_metrics(t_first, t_total, n_tokens, batch_size) -> dict
4. measure_peak_memory_mb(fn)         -> float   (megabytes)

Run the tests (no GPU needed for them):
    python -m pytest tests/test_bench.py -v

Run the real benchmark on your GPU:
    python -m benchmarks.bench
"""

import csv
import os
import statistics
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# ---------------------------------------------------------------------------
# 1. time_call
# ---------------------------------------------------------------------------
def time_call(fn, use_cuda: bool = True) -> float:
    """
    Call fn() once and return how long it took, in SECONDS.

    Requirements
    - Use time.perf_counter() for the clock.
    - If use_cuda is True, call torch.cuda.synchronize() both BEFORE starting
      the clock and BEFORE stopping it.
    - If use_cuda is False, never touch torch.cuda.
    - The return value of fn() is ignored.

    Example
        time_call(lambda: time.sleep(0.05), use_cuda=False)  ->  ~0.05

    Think about it
        Why synchronize BEFORE starting the clock too, not only before
        stopping it?
    """

    if use_cuda:
        torch.cuda.synchronize()
    start = time.perf_counter()

    fn()

    if use_cuda:
        torch.cuda.synchronize()
    end = time.perf_counter()

    return end - start


# ---------------------------------------------------------------------------
# 2. benchmark
# ---------------------------------------------------------------------------
def benchmark(fn, warmup: int = 3, repeats: int = 10, use_cuda: bool = True) -> float:
    """
    Run fn() `warmup` times without timing, then time it `repeats` times with
    time_call. Return the MEDIAN of the timed runs, in seconds.

    Requirements
    - fn must be called exactly warmup + repeats times in total.
    - Warm-up calls are not timed and do not affect the result.
    - Use the median, not the mean.
    - Raise ValueError if repeats < 1 or warmup < 0.

    Example
        timed runs of 0.10, 0.11, 0.50, 0.10, 0.12 seconds  ->  0.11

    Think about it
        Why is the median a better summary than the mean here?
    """
    if repeats < 1 or warmup < 0:
        raise ValueError("repeats must be >= 1 and warmup must be >= 0")

    for _ in range(warmup):
        fn()

    times = [time_call(fn, use_cuda) for _ in range(repeats)]
    return statistics.median(times)


# ---------------------------------------------------------------------------
# 3. compute_metrics
# ---------------------------------------------------------------------------
def compute_metrics(t_first: float, t_total: float, n_tokens: int, batch_size: int = 1) -> dict:
    """
    Turn two timings into the standard inference metrics.

    Inputs
        t_first    seconds to generate exactly 1 new token
        t_total    seconds to generate n_tokens new tokens
        n_tokens   number of new tokens in the t_total run (per sequence)
        batch_size number of sequences generated in parallel

    Return a dict with exactly these keys:
        "ttft_ms"     time to first token, in milliseconds
        "tpot_ms"     average time per output token AFTER the first one, in ms
        "tokens_per_s" total throughput: every token of every sequence in the
                       t_total run, divided by t_total

    Requirements
    - Raise ValueError if n_tokens < 2 (TPOT is undefined with only 1 token).
    - Raise ValueError if t_total <= t_first, or if either time is <= 0.
    - Raise ValueError if batch_size < 1.
    - Do not round; the caller formats the output.

    Example 1
        t_first=0.020, t_total=0.655, n_tokens=128, batch_size=1
        -> {"ttft_ms": 20.0, "tpot_ms": 5.0, "tokens_per_s": 195.419...}

    Example 2
        t_first=0.030, t_total=0.330, n_tokens=101, batch_size=4
        -> {"ttft_ms": 30.0, "tpot_ms": 3.0, "tokens_per_s": 1224.24...}

    Think about it
        How many tokens are produced AFTER the first one in the t_total run?
    """
    if n_tokens < 2:
        raise ValueError("n_tokens must be >= 2 to compute TPOT")
    if t_first <= 0 or t_total <= 0:
        raise ValueError("times must be positive")
    if t_total <= t_first:
        raise ValueError("t_total must be greater than t_first")
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")

    ttft_ms = t_first * 1000
    tpot_ms = (t_total - t_first) / (n_tokens - 1) * 1000
    tokens_per_s = batch_size * n_tokens / t_total

    return {"ttft_ms": ttft_ms, "tpot_ms": tpot_ms, "tokens_per_s": tokens_per_s}


# ---------------------------------------------------------------------------
# 4. measure_peak_memory_mb
# ---------------------------------------------------------------------------
def measure_peak_memory_mb(fn) -> float:
    """
    Run fn() once on the GPU and return the PEAK GPU memory allocated during
    the call, in megabytes (1 MB = 1024 * 1024 bytes).

    Requirements
    - Reset PyTorch's peak-memory counter before calling fn
      (look at torch.cuda.reset_peak_memory_stats).
    - Synchronize after fn so all GPU work has finished.
    - Read the peak with torch.cuda.max_memory_allocated.

    Think about it
        This number includes the model weights that are already loaded.
        How could you separate "weights" from "memory used by generation"?
    """
    torch.cuda.reset_peak_memory_stats()

    fn()

    torch.cuda.synchronize()
    peak_bytes = torch.cuda.max_memory_allocated()
    return peak_bytes / (1024 * 1024)

# ===========================================================================
# Template code below: no changes needed
# ===========================================================================
MODEL_DIR = os.path.join("models", "Qwen2.5-0.5B")
PROMPT = "The history of computing began with mechanical calculators, and"
N_TOKENS = 128
BATCH_SIZE = 1
WARMUP = 3
REPEATS = 10
RESULTS_CSV = os.path.join("results", "stage0_baseline.csv")


def load_model(model_dir: str):
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.bfloat16)
    model = model.to("cuda").eval()
    return model, tokenizer


def make_generate_fn(model, tokenizer, prompt: str, n_new: int, batch_size: int):
    """Return a zero-argument function that generates exactly n_new tokens."""
    inputs = tokenizer([prompt] * batch_size, return_tensors="pt").to("cuda")

    def run():
        with torch.inference_mode():
            return model.generate(
                **inputs,
                max_new_tokens=n_new,
                min_new_tokens=n_new,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )

    return run, inputs["input_ids"].shape[1]


def save_results(row: dict, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    new_file = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if new_file:
            writer.writeheader()
        writer.writerow(row)


def main() -> None:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available. Check your PyTorch install.")

    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Loading {MODEL_DIR} ...")
    model, tokenizer = load_model(MODEL_DIR)
    weights_mb = torch.cuda.memory_allocated() / (1024 * 1024)

    gen_first, prompt_len = make_generate_fn(model, tokenizer, PROMPT, 1, BATCH_SIZE)
    gen_full, _ = make_generate_fn(model, tokenizer, PROMPT, N_TOKENS, BATCH_SIZE)

    print(f"Prompt: {prompt_len} tokens | new tokens: {N_TOKENS} | batch: {BATCH_SIZE}")
    print(f"Warm-up {WARMUP}, repeats {REPEATS} ...")

    t_first = benchmark(gen_first, warmup=WARMUP, repeats=REPEATS)
    t_total = benchmark(gen_full, warmup=WARMUP, repeats=REPEATS)
    metrics = compute_metrics(t_first, t_total, N_TOKENS, BATCH_SIZE)
    peak_mb = measure_peak_memory_mb(gen_full)

    print()
    print(f"Weights in VRAM : {weights_mb:8.1f} MB")
    print(f"Peak VRAM       : {peak_mb:8.1f} MB")
    print(f"TTFT            : {metrics['ttft_ms']:8.2f} ms")
    print(f"TPOT            : {metrics['tpot_ms']:8.2f} ms")
    print(f"Throughput      : {metrics['tokens_per_s']:8.1f} tokens/s")

    sample = tokenizer.decode(gen_full()[0], skip_special_tokens=True)
    print("\nSample output:\n" + sample)

    save_results(
        {
            "stage": "0-hf-baseline",
            "model": os.path.basename(MODEL_DIR),
            "batch": BATCH_SIZE,
            "prompt_tokens": prompt_len,
            "new_tokens": N_TOKENS,
            "ttft_ms": round(metrics["ttft_ms"], 3),
            "tpot_ms": round(metrics["tpot_ms"], 3),
            "tokens_per_s": round(metrics["tokens_per_s"], 2),
            "weights_mb": round(weights_mb, 1),
            "peak_mb": round(peak_mb, 1),
        },
        RESULTS_CSV,
    )
    print(f"\nSaved to {RESULTS_CSV}")


if __name__ == "__main__":
    main()
