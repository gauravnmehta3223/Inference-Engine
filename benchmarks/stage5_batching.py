"""
Stage 5 experiment: how much does batching help on this GPU?

No changes needed in this file.

    python -m benchmarks.stage5_batching
    python -m benchmarks.stage5_batching --max-batch 32 --requests 16     # quicker

  A. Static batching, batch size 1 ... --max-batch, 128 new tokens each:
     throughput (tokens/s), time per step, peak memory.
  B. A workload of --requests requests with different output lengths
     (16-256 tokens), 8 at a time: static batching vs. continuous batching.

Outputs (in results/): stage5_batch_sweep.csv, stage5_workload.csv, stage5_batching.png
"""

import argparse
import csv
import os
import random
import time

import torch

from benchmarks.bench import benchmark, measure_peak_memory_mb
from engine.batched_model import BatchedModel
from engine.batching import ContinuousBatcher, generate_batched
from engine.cached import CachedModel
from engine.kv_cache import kv_cache_bytes

PROMPTS = [
    "The history of computing began with mechanical calculators, and",
    "Once upon a time, in a small village by the sea,",
    "The three most important things to know about photosynthesis are",
    "Here is a simple recipe for bread:",
    "In 1969, the first humans landed on the Moon. The mission",
    "The main difference between a list and a tuple in Python is",
    "Dear team, thank you all for",
    "Volcanoes form when",
]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=os.path.join("models", "SmolLM2-135M"))
    p.add_argument("--max-batch", type=int, default=128)
    p.add_argument("--new-tokens", type=int, default=128)
    p.add_argument("--requests", type=int, default=32)
    p.add_argument("--slots", type=int, default=8)
    return p.parse_args()


def sync(use_cuda):
    if use_cuda:
        torch.cuda.synchronize()


def write_csv(path, header, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def main():
    args = parse_args()
    use_cuda = torch.cuda.is_available()
    device = "cuda" if use_cuda else "cpu"
    dtype = torch.bfloat16 if use_cuda else torch.float32
    if use_cuda:
        torch.cuda.set_per_process_memory_fraction(0.9)

    from transformers import AutoTokenizer

    model_name = os.path.basename(os.path.normpath(args.model))
    print(f"Loading {args.model} on {device} ({dtype}) ...")
    tok = AutoTokenizer.from_pretrained(args.model)
    bm = BatchedModel(args.model, device=device, dtype=dtype)
    cm = CachedModel.__new__(CachedModel)            # the Stage 3 forward, sharing bm's weights
    cm.__dict__.update(bm.__dict__)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    prompt_ids = [tok(p)["input_ids"] for p in PROMPTS]

    # ------------------------------------------------------------------ A
    n = args.new_tokens
    sizes = [b for b in (1, 2, 4, 8, 16, 32, 64, 128) if b <= args.max_batch]
    print(f"\n[A] Static batching, {n} new tokens per request")
    print(f"    {'batch':>5} | {'tokens/s':>9} | {'ms/step':>8} | {'peak MB':>8} | {'KV cache MB':>11}")
    sweep = []
    for b in sizes:
        prompts = [prompt_ids[i % len(prompt_ids)] for i in range(b)]
        run = lambda: generate_batched(bm, prompts, n, pad_id=pad_id)  # noqa: E731
        t = benchmark(run, warmup=1, repeats=3, use_cuda=use_cuda)
        peak = measure_peak_memory_mb(run) if use_cuda else float("nan")
        kv = kv_cache_bytes(bm.cfg, b, max(len(p) for p in prompts) + n) / 2**20
        tps, ms = b * n / t, t / n * 1000
        sweep.append((b, tps, ms, peak, kv))
        print(f"    {b:5d} | {tps:9.1f} | {ms:8.2f} | {peak:8.1f} | {kv:11.1f}")
    write_csv(os.path.join("results", "stage5_batch_sweep.csv"),
              ["batch", "tokens_per_s", "ms_per_step", "peak_mb", "kv_cache_mb"],
              [(b, round(a, 2), round(c, 3), round(d, 1), round(e, 2)) for b, a, c, d, e in sweep])
    print(f"    throughput at batch {sizes[-1]} vs batch 1: {sweep[-1][1] / sweep[0][1]:.1f}x")

    # ------------------------------------------------------------------ B
    rng = random.Random(0)
    reqs = [(prompt_ids[i % len(prompt_ids)], rng.randint(16, 256)) for i in range(args.requests)]
    useful = sum(lim for _, lim in reqs)
    s = args.slots
    print(f"\n[B] {len(reqs)} requests, output lengths 16-256 ({useful:,} tokens), {s} at a time")

    # static: groups of s, each runs until its longest request is done
    generate_batched(bm, [p for p, _ in reqs[:s]], 4, pad_id=pad_id)          # warm-up
    sync(use_cuda)
    t0 = time.perf_counter()
    static_steps, static_finish = 0, []
    for g in range(0, len(reqs), s):
        group = reqs[g:g + s]
        generate_batched(bm, [p for p, _ in group], [lim for _, lim in group], pad_id=pad_id)
        static_steps += max(lim for _, lim in group)
        static_finish += [static_steps] * len(group)
    sync(use_cuda)
    static_t = time.perf_counter() - t0

    # continuous: s slots, refilled as requests finish
    cb = ContinuousBatcher(cm, n_slots=s, max_len=max(len(p) for p, _ in reqs) + 256)
    cb.run(reqs[:s][:2])                                                       # warm-up
    sync(use_cuda)
    t0 = time.perf_counter()
    cb.run(reqs)
    sync(use_cuda)
    cont_t = time.perf_counter() - t0

    rows = []
    for name, t, steps, finish in (("static", static_t, static_steps, static_finish),
                                   ("continuous", cont_t, cb.decode_steps, cb.finish_step)):
        util = useful / (steps * s)
        mean_finish = sum(finish) / len(finish)
        rows.append((name, t, useful / t, steps, util, mean_finish))
        print(f"    {name:10s} {t:6.1f} s | {useful / t:7.1f} tokens/s | {steps:5d} batched steps | "
              f"slot use {util:5.1%} | mean finish at step {mean_finish:6.1f}")
    print(f"    continuous vs static: {static_t / cont_t:.2f}x faster overall")
    write_csv(os.path.join("results", "stage5_workload.csv"),
              ["mode", "seconds", "tokens_per_s", "batched_steps", "slot_utilization", "mean_finish_step"],
              [(a, round(b, 3), round(c, 2), d, round(e, 4), round(f, 2)) for a, b, c, d, e, f in rows])

    # ------------------------------------------------------------------ plot
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\nmatplotlib not installed; skipping the plot.")
        return

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    bs = [r[0] for r in sweep]
    ax = axes[0, 0]
    ax.plot(bs, [r[1] for r in sweep], "o-", color="#55A868", label="measured")
    ax.plot(bs, [sweep[0][1] * b for b in bs], "--", color="gray", label="perfect scaling")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("batch size")
    ax.set_ylabel("tokens/s")
    ax.set_title("Throughput")
    ax.grid(alpha=0.3, which="both")
    ax.legend()

    ax = axes[0, 1]
    ax.plot(bs, [r[2] for r in sweep], "o-", color="#C44E52")
    ax.set_xscale("log", base=2)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("batch size")
    ax.set_ylabel("ms per step (each request's TPOT)")
    ax.set_title("Latency per step")
    ax.grid(alpha=0.3)

    names = [r[0] for r in rows]
    ax = axes[1, 0]
    bars = ax.bar(names, [r[2] for r in rows], color=["#8172B3", "#4C72B0"])
    ax.bar_label(bars, fmt="%.0f tok/s")
    ax.set_title(f"Mixed workload: useful tokens/s ({len(reqs)} requests, {s} slots)")
    ax.grid(alpha=0.3, axis="y")

    ax = axes[1, 1]
    bars = ax.bar(names, [r[5] for r in rows], color=["#8172B3", "#4C72B0"])
    ax.bar_label(bars, fmt="%.0f")
    ax.set_title("Mean step at which a request finishes (lower = less waiting)")
    ax.grid(alpha=0.3, axis="y")

    gpu = torch.cuda.get_device_name(0) if use_cuda else "CPU"
    fig.suptitle(f"Stage 5: batching, {model_name} on {gpu}")
    fig.tight_layout()
    path = os.path.join("results", "stage5_batching.png")
    fig.savefig(path, dpi=130)
    print(f"\nPlot saved to {path}")


if __name__ == "__main__":
    main()