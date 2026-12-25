"""
Stage 2 experiment: how does the naive loop's step time grow with length?

No changes needed in this file. It uses your functions from
engine/generate.py, your Model from Stage 1, and your Stage 0 harness.

    python -m benchmarks.stage2_naive
    python -m benchmarks.stage2_naive --new-tokens 512 --max-len 2048   # quicker

It runs three measurements:
  A. Real generation: the time of every step while generating --new-tokens tokens.
  B. A sweep: one forward pass at lengths 16 ... --max-len. A naive step at
     length T IS one forward pass at length T, so this shows the same curve
     over a wider range, faster.
  C. Stage 0 metrics (TTFT, TPOT, throughput, peak VRAM) for the results table.

Outputs (in results/):
  stage2_steps.csv    per-step times from A
  stage2_sweep.csv    forward-pass times from B
  stage2_naive.png    the plot
  stage2_naive.csv    the metrics row from C
"""

import argparse
import csv
import os
import time

import torch
from transformers import AutoTokenizer

from benchmarks.bench import benchmark, compute_metrics, measure_peak_memory_mb, save_results
from engine.generate import fit_quadratic, generate_naive, tokens_processed_cached, tokens_processed_naive
from engine.model import Model

PROMPT = "The history of computing began with mechanical calculators, and"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=os.path.join("models", "SmolLM2-135M"))
    p.add_argument("--new-tokens", type=int, default=1024, help="tokens to generate in measurement A")
    p.add_argument("--max-len", type=int, default=4096, help="longest sequence in sweep B")
    p.add_argument("--metric-tokens", type=int, default=128, help="tokens for the TPOT measurement in C")
    return p.parse_args()


def write_csv(path, header, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def hf_baseline_tpot(model_name):
    """TPOT of Hugging Face generate() from Stage 0, if it was recorded."""
    path = os.path.join("results", "stage0_baseline.csv")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        rows = [r for r in csv.DictReader(f) if r.get("model") == model_name]
    return float(rows[-1]["tpot_ms"]) if rows else None


def main():
    args = parse_args()
    use_cuda = torch.cuda.is_available()
    device = "cuda" if use_cuda else "cpu"
    dtype = torch.bfloat16 if use_cuda else torch.float32
    if not use_cuda:
        print("WARNING: CUDA not available, running on CPU in float32 (slow).")

    model_name = os.path.basename(os.path.normpath(args.model))
    print(f"Loading {args.model} on {device} ({dtype}) ...")
    tok = AutoTokenizer.from_pretrained(args.model)
    model = Model(args.model, device=device, dtype=dtype)
    prompt_ids = tok([PROMPT], return_tensors="pt")["input_ids"].to(device)
    p = prompt_ids.shape[1]

    # ------------------------------------------------------------------ A
    print(f"\n[A] Generating {args.new_tokens} tokens with the naive loop ...")
    generate_naive(model, prompt_ids, 5)                                  # warm-up
    step_times = []
    t0 = time.perf_counter()
    out = generate_naive(model, prompt_ids, args.new_tokens, step_times=step_times)
    total_s = time.perf_counter() - t0
    step_lens = [p + i for i in range(len(step_times))]                   # positions processed at each step
    step_ms = [t * 1000 for t in step_times]
    write_csv(os.path.join("results", "stage2_steps.csv"), ["step", "seq_len", "ms"],
              [(i + 1, n, round(ms, 4)) for i, (n, ms) in enumerate(zip(step_lens, step_ms))])
    print(f"    first step {step_ms[0]:.1f} ms, last step {step_ms[-1]:.1f} ms, total {total_s:.1f} s")
    print(f"    positions processed: naive {tokens_processed_naive(p, len(step_times)):,} "
          f"vs. with a KV cache {tokens_processed_cached(p, len(step_times)):,}")

    # ------------------------------------------------------------------ B
    lengths = [n for n in (16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192) if n <= args.max_len]
    print(f"\n[B] Forward-pass sweep at lengths {lengths} ...")
    sweep_ms = []
    for n in lengths:
        ids = torch.randint(0, model.cfg.vocab_size, (1, n), device=device)
        ms = benchmark(lambda: model(ids), warmup=2, repeats=5, use_cuda=use_cuda) * 1000
        sweep_ms.append(ms)
        print(f"    T = {n:5d}: {ms:8.2f} ms")
    write_csv(os.path.join("results", "stage2_sweep.csv"), ["seq_len", "ms"],
              [(n, round(ms, 4)) for n, ms in zip(lengths, sweep_ms)])

    c0, c1, c2 = fit_quadratic(lengths, sweep_ms)
    print(f"\n    fit: ms = {c0:.3f} + {c1:.5f} * T + {c2:.3e} * T^2")
    if c1 > 0 and c2 > 0:
        print(f"    the T^2 term overtakes the T term at T ~ {c1 / c2:,.0f}")

    # ------------------------------------------------------------------ C
    n = args.metric_tokens
    print(f"\n[C] Stage 0 metrics ({n} new tokens) ...")
    t_first = benchmark(lambda: generate_naive(model, prompt_ids, 1), warmup=2, repeats=5, use_cuda=use_cuda)
    t_total = benchmark(lambda: generate_naive(model, prompt_ids, n), warmup=1, repeats=3, use_cuda=use_cuda)
    metrics = compute_metrics(t_first, t_total, n, 1)
    peak = measure_peak_memory_mb(lambda: generate_naive(model, prompt_ids, n)) if use_cuda else float("nan")
    print(f"    TTFT {metrics['ttft_ms']:.2f} ms | TPOT {metrics['tpot_ms']:.2f} ms | "
          f"{metrics['tokens_per_s']:.1f} tokens/s | peak {peak:.1f} MB")
    save_results({
        "stage": "2-naive", "model": model_name, "batch": 1, "prompt_tokens": p, "new_tokens": n,
        "ttft_ms": round(metrics["ttft_ms"], 3), "tpot_ms": round(metrics["tpot_ms"], 3),
        "tokens_per_s": round(metrics["tokens_per_s"], 2), "peak_mb": round(peak, 1),
    }, os.path.join("results", "stage2_naive.csv"))

    # ------------------------------------------------------------------ plot
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\nmatplotlib not installed; skipping the plot (pip install matplotlib).")
        return

    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.plot(step_lens, step_ms, color="#4C72B0", lw=1, alpha=0.6, label="A: naive generation, each step")
    ax.plot(lengths, sweep_ms, "o", color="#DD8452", ms=6, label="B: one forward pass at length T")
    xs = torch.linspace(min(lengths), max(lengths), 200).tolist()
    ax.plot(xs, [c0 + c1 * x + c2 * x * x for x in xs], "--", color="#DD8452", lw=1.5,
            label=f"fit: {c0:.1f} + {c1:.4f}·T + {c2:.2e}·T²")
    hf = hf_baseline_tpot(model_name)
    if hf is not None:
        ax.axhline(hf, color="#55A868", ls=":", lw=2, label=f"Stage 0: HF generate() TPOT ({hf:.1f} ms, uses a KV cache)")
    ax.set_xlabel("sequence length T (positions processed in the step)")
    ax.set_ylabel("time per step (ms)")
    ax.set_title(f"Stage 2: naive generation, {model_name} on {torch.cuda.get_device_name(0) if use_cuda else 'CPU'}")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    path = os.path.join("results", "stage2_naive.png")
    fig.savefig(path, dpi=130)
    print(f"\nPlot saved to {path}")
    print("Sample:", repr(tok.decode(out[0, : p + 40], skip_special_tokens=True)))


if __name__ == "__main__":
    main()
