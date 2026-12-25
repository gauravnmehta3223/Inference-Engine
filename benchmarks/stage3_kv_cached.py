"""
Stage 3 experiment: what does the KV cache buy on this GPU?

No changes needed in this file.

    python -m benchmarks.stage3_kv_cache
    python -m benchmarks.stage3_kv_cache --long-tokens 1024 --mem-tokens 512   # quicker

  A. Correctness in bf16: do the naive and cached loops produce the same tokens?
  B. Metrics at --metric-tokens new tokens: naive vs. cached (static) vs. cached (concat).
  C. Decode-step time across a long generation (--long-tokens), compared with
     the naive loop's steps from Stage 2 (results/stage2_steps.csv).
  D. GPU memory reserved at every step: preallocated cache vs. torch.cat cache.

Outputs (in results/):
  stage3_kv_cache.csv   metrics rows from B
  stage3_steps.csv      per-step decode times from C
  stage3_memory.csv     reserved memory per step from D
  stage3_kv_cache.png   the plot
"""

import argparse
import csv
import os

import torch

from benchmarks.bench import benchmark, compute_metrics, measure_peak_memory_mb, save_results
from engine.cached import CachedModel, generate_cached, kv_cache_bytes
from engine.generate import generate_naive, greedy_next_token
from engine.model import Model

PROMPT = "The history of computing began with mechanical calculators, and"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=os.path.join("models", "SmolLM2-135M"))
    p.add_argument("--metric-tokens", type=int, default=128)
    p.add_argument("--long-tokens", type=int, default=2048)
    p.add_argument("--mem-tokens", type=int, default=1024)
    return p.parse_args()


def write_csv(path, header, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def read_stage2_steps():
    path = os.path.join("results", "stage2_steps.csv")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        rows = list(csv.DictReader(f))
    return [int(r["seq_len"]) for r in rows], [float(r["ms"]) for r in rows]


def reserved_per_step(model, prompt_ids, n, kind, use_cuda):
    """Generate n tokens with a cache of the given kind; record reserved MB after every step."""
    if not use_cuda:
        return []
    torch.cuda.empty_cache()
    cache = model.new_cache(prompt_ids.shape[0], prompt_ids.shape[1] + n, kind=kind)
    nxt, out = prompt_ids, []
    with torch.inference_mode():
        for _ in range(n):
            nxt = greedy_next_token(model.forward(nxt, cache))
            out.append(torch.cuda.memory_reserved() / 2**20)
    torch.cuda.synchronize()
    return out


def main():
    args = parse_args()
    use_cuda = torch.cuda.is_available()
    device = "cuda" if use_cuda else "cpu"
    dtype = torch.bfloat16 if use_cuda else torch.float32
    if use_cuda:
        torch.cuda.set_per_process_memory_fraction(0.9)
    else:
        print("WARNING: CUDA not available, running on CPU in float32 (slow).")

    from transformers import AutoTokenizer

    model_name = os.path.basename(os.path.normpath(args.model))
    print(f"Loading {args.model} on {device} ({dtype}) ...")
    tok = AutoTokenizer.from_pretrained(args.model)
    cm = CachedModel(args.model, device=device, dtype=dtype)
    base = Model.__new__(Model)                  # the Stage 1 forward, sharing cm's weights
    base.__dict__.update(cm.__dict__)
    prompt_ids = tok([PROMPT], return_tensors="pt")["input_ids"].to(device)
    p = prompt_ids.shape[1]

    one = kv_cache_bytes(cm.cfg, 1, 1)
    full = kv_cache_bytes(cm.cfg, 1, cm.cfg.max_position_embeddings)
    print(f"KV cache: {one:,} bytes per token | full context ({cm.cfg.max_position_embeddings:,} tokens): "
          f"{full / 2**20:,.0f} MB per sequence, {64 * full / 2**30:,.1f} GB for a batch of 64")

    # ------------------------------------------------------------------ A
    print("\n[A] bf16 correctness: naive vs. cached, 64 tokens")
    naive_out = generate_naive(base, prompt_ids, 64)
    cached_out = generate_cached(cm, prompt_ids, 64)
    same = (naive_out[0, p:] == cached_out[0, p:]).int()
    first_diff = int((same == 0).nonzero()[0]) if (same == 0).any() else None
    if first_diff is None:
        print("    identical tokens")
    else:
        print(f"    identical for the first {first_diff} tokens, then they differ "
              "(bf16 rounding differs between a full pass and a 1-token pass)")

    # ------------------------------------------------------------------ B
    n = args.metric_tokens
    print(f"\n[B] Metrics, {n} new tokens")
    variants = {
        "naive": lambda k: generate_naive(base, prompt_ids, k),
        "cached-static": lambda k: generate_cached(cm, prompt_ids, k, cache_kind="static"),
        "cached-concat": lambda k: generate_cached(cm, prompt_ids, k, cache_kind="concat"),
    }
    results = {}
    for name, run in variants.items():
        t_first = benchmark(lambda: run(1), warmup=2, repeats=5, use_cuda=use_cuda)
        t_total = benchmark(lambda: run(n), warmup=1, repeats=3, use_cuda=use_cuda)
        m = compute_metrics(t_first, t_total, n, 1)
        peak = measure_peak_memory_mb(lambda: run(n)) if use_cuda else float("nan")
        results[name] = (m, peak)
        print(f"    {name:14s} TTFT {m['ttft_ms']:7.2f} ms | TPOT {m['tpot_ms']:7.2f} ms | "
              f"{m['tokens_per_s']:6.1f} tok/s | peak {peak:7.1f} MB")
        save_results({
            "stage": f"3-{name}", "model": model_name, "batch": 1, "prompt_tokens": p, "new_tokens": n,
            "ttft_ms": round(m["ttft_ms"], 3), "tpot_ms": round(m["tpot_ms"], 3),
            "tokens_per_s": round(m["tokens_per_s"], 2), "peak_mb": round(peak, 1),
        }, os.path.join("results", "stage3_kv_cache.csv"))
    speedup = results["naive"][0]["tpot_ms"] / results["cached-static"][0]["tpot_ms"]
    print(f"    TPOT speedup, static cache vs. naive: {speedup:.2f}x")

    # ------------------------------------------------------------------ C
    print(f"\n[C] Decode-step times over {args.long_tokens} tokens (static cache)")
    step_times = []
    generate_cached(cm, prompt_ids, args.long_tokens, step_times=step_times)
    decode_pos = [p + i for i in range(1, len(step_times))]          # decode step i attends to p + i positions
    decode_ms = [t * 1000 for t in step_times[1:]]
    write_csv(os.path.join("results", "stage3_steps.csv"), ["position", "ms"],
              [(pos, round(ms, 4)) for pos, ms in zip(decode_pos, decode_ms)])
    k = max(1, len(decode_ms) // 10)
    print(f"    prefill {step_times[0] * 1000:.1f} ms | first decode steps ~{sum(decode_ms[:k]) / k:.1f} ms | "
          f"last decode steps ~{sum(decode_ms[-k:]) / k:.1f} ms")

    # ------------------------------------------------------------------ D
    print(f"\n[D] Reserved GPU memory over {args.mem_tokens} tokens")
    mem_static = reserved_per_step(cm, prompt_ids, args.mem_tokens, "static", use_cuda)
    mem_concat = reserved_per_step(cm, prompt_ids, args.mem_tokens, "concat", use_cuda)
    if use_cuda:
        write_csv(os.path.join("results", "stage3_memory.csv"), ["step", "static_mb", "concat_mb"],
                  [(i + 1, round(a, 1), round(b, 1)) for i, (a, b) in enumerate(zip(mem_static, mem_concat))])
        print(f"    static: {mem_static[0]:.0f} -> {mem_static[-1]:.0f} MB | concat: {mem_concat[0]:.0f} -> {mem_concat[-1]:.0f} MB")
    else:
        print("    skipped (needs CUDA)")

    # ------------------------------------------------------------------ plot
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\nmatplotlib not installed; skipping the plot.")
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    s2 = read_stage2_steps()
    if s2 is not None:
        ax1.plot(*s2, color="#C44E52", lw=1, alpha=0.7, label="Stage 2: naive loop, each step")
    ax1.plot(decode_pos, decode_ms, color="#4C72B0", lw=1, alpha=0.8, label="Stage 3: KV cache, each decode step")
    ax1.set_xlabel("position in the sequence")
    ax1.set_ylabel("time per step (ms)")
    ax1.set_title("Step time")
    ax1.set_ylim(bottom=0)
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=9)

    if use_cuda:
        ax2.plot(range(1, len(mem_concat) + 1), mem_concat, color="#DD8452", label="torch.cat cache")
        ax2.plot(range(1, len(mem_static) + 1), mem_static, color="#55A868", label="preallocated cache")
        ax2.legend(fontsize=9)
    else:
        ax2.text(0.5, 0.5, "needs CUDA", ha="center", va="center", transform=ax2.transAxes)
    ax2.set_xlabel("generated tokens")
    ax2.set_ylabel("PyTorch reserved memory (MB)")
    ax2.set_title("Memory")
    ax2.grid(alpha=0.3)

    gpu = torch.cuda.get_device_name(0) if use_cuda else "CPU"
    fig.suptitle(f"Stage 3: KV cache, {model_name} on {gpu}")
    fig.tight_layout()
    path = os.path.join("results", "stage3_kv_cache.png")
    fig.savefig(path, dpi=130)
    print(f"\nPlot saved to {path}")


if __name__ == "__main__":
    main()
