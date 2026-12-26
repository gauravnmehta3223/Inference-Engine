"""
Stage 4 experiment: how do the sampling settings change the text?

No changes needed in this file.

    python -m benchmarks.stage4_sampling
    python -m benchmarks.stage4_sampling --seeds 2 --new-tokens 64     # quicker

For each setting it generates text from several prompts and seeds, then measures:

  distinct-2       unique pairs of consecutive tokens / all pairs (higher = more varied)
  repeated 4-grams share of 4-token sequences that already appeared (higher = more looping)
  model perplexity how surprised the UNMODIFIED model is by the generated text
                   (lower = more predictable; very high = the text has gone off the rails)

It also measures TPOT for greedy vs. the sampling filters (top-p sorts the
whole vocabulary at every step).

Outputs (in results/):
  stage4_sampling.csv    the metrics per setting
  stage4_samples.txt     every generated text, to read
  stage4_sampling.png    the plot
"""

import argparse
import csv
import math
import os

import torch

from benchmarks.bench import benchmark, compute_metrics
from engine.cached import CachedModel
from engine.sampling import SamplingParams, generate_sampled

PROMPTS = [
    "The history of computing began with mechanical calculators, and",
    "Once upon a time, in a small village by the sea,",
    "The three most important things to know about photosynthesis are",
]

SETTINGS = {
    "greedy": SamplingParams(temperature=0.0),
    "greedy + rep 1.2": SamplingParams(temperature=0.0, repetition_penalty=1.2),
    "T=0.7": SamplingParams(temperature=0.7),
    "T=1.0": SamplingParams(temperature=1.0),
    "T=1.5": SamplingParams(temperature=1.5),
    "T=1.0, top-k 50": SamplingParams(temperature=1.0, top_k=50),
    "T=1.0, top-p 0.9": SamplingParams(temperature=1.0, top_p=0.9),
    "T=0.8, top-p 0.95, rep 1.1": SamplingParams(temperature=0.8, top_p=0.95, repetition_penalty=1.1),
}

TIMED = ["greedy", "T=1.0", "T=1.0, top-k 50", "T=1.0, top-p 0.9", "T=0.8, top-p 0.95, rep 1.1"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=os.path.join("models", "SmolLM2-135M"))
    p.add_argument("--new-tokens", type=int, default=96)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--metric-tokens", type=int, default=128)
    return p.parse_args()


def distinct_n(tokens, n):
    grams = [tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]
    return len(set(grams)) / len(grams) if grams else 0.0


def repeated_ngrams(tokens, n):
    grams = [tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]
    return 1 - len(set(grams)) / len(grams) if grams else 0.0


@torch.inference_mode()
def model_perplexity(model, seq, prompt_len):
    """exp(mean negative log-likelihood) of the generated tokens under the plain model."""
    cache = model.new_cache(1, seq.shape[1])
    logits = model.forward(seq, cache, last_only=False).float()
    logp = torch.log_softmax(logits[0, prompt_len - 1:-1], dim=-1)
    targets = seq[0, prompt_len:]
    nll = -logp.gather(1, targets[:, None]).mean().item()
    return math.exp(nll)


def make_generator(device, seed):
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    return g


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
    cm = CachedModel(args.model, device=device, dtype=dtype)
    prompts = [tok([p], return_tensors="pt")["input_ids"].to(device) for p in PROMPTS]

    # ------------------------------------------------------------------ text and quality
    print(f"\n[A] {len(SETTINGS)} settings x {len(PROMPTS)} prompts x {args.seeds} seeds, {args.new_tokens} tokens each")
    rows, samples = [], []
    for name, params in SETTINGS.items():
        d2, r4, ppl = [], [], []
        seeds = 1 if params.temperature == 0 else args.seeds       # greedy is deterministic
        for pi, ids in enumerate(prompts):
            p = ids.shape[1]
            for seed in range(seeds):
                out = generate_sampled(cm, ids, args.new_tokens, params, generator=make_generator(device, seed))
                gen = out[0, p:].tolist()
                d2.append(distinct_n(gen, 2))
                r4.append(repeated_ngrams(gen, 4))
                ppl.append(model_perplexity(cm, out, p))
                samples.append((name, pi, seed, tok.decode(out[0], skip_special_tokens=True)))
        row = (name, sum(d2) / len(d2), sum(r4) / len(r4), sorted(ppl)[len(ppl) // 2])
        rows.append(row)
        print(f"    {name:28s} distinct-2 {row[1]:.2f} | repeated 4-grams {row[2]:.2f} | perplexity (median) {row[3]:7.1f}")

    os.makedirs("results", exist_ok=True)
    with open(os.path.join("results", "stage4_sampling.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["setting", "distinct_2", "repeated_4grams", "median_perplexity"])
        w.writerows((n, round(a, 4), round(b, 4), round(c, 2)) for n, a, b, c in rows)
    with open(os.path.join("results", "stage4_samples.txt"), "w", encoding="utf-8") as f:
        for name, pi, seed, text in samples:
            f.write(f"=== {name} | prompt {pi} | seed {seed} ===\n{text}\n\n")

    print("\n    First prompt, seed 0:")
    for name, pi, seed, text in samples:
        if pi == 0 and seed == 0:
            short = text.replace("\n", " ")
            print(f"    [{name}] {short[:220]}{'...' if len(short) > 220 else ''}")

    # ------------------------------------------------------------------ speed
    n = args.metric_tokens
    print(f"\n[B] TPOT, {n} new tokens")
    tpot = {}
    ids = prompts[0]
    for name in TIMED:
        params = SETTINGS[name]

        def run(k, params=params):
            return generate_sampled(cm, ids, k, params, generator=make_generator(device, 0))

        t_first = benchmark(lambda: run(1), warmup=2, repeats=5, use_cuda=use_cuda)
        t_total = benchmark(lambda: run(n), warmup=1, repeats=3, use_cuda=use_cuda)
        m = compute_metrics(t_first, t_total, n, 1)
        tpot[name] = m["tpot_ms"]
        print(f"    {name:28s} TPOT {m['tpot_ms']:7.2f} ms | {m['tokens_per_s']:6.1f} tok/s")

    # ------------------------------------------------------------------ plot
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\nmatplotlib not installed; skipping the plot.")
        return

    names = [r[0] for r in rows]
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    panels = [
        (axes[0, 0], [r[1] for r in rows], "distinct-2 (higher = more varied)", "#4C72B0"),
        (axes[0, 1], [r[2] for r in rows], "repeated 4-grams (higher = more looping)", "#C44E52"),
        (axes[1, 0], [r[3] for r in rows], "model perplexity of the text (median)", "#8172B3"),
    ]
    for ax, values, title, color in panels:
        bars = ax.barh(names, values, color=color)
        ax.bar_label(bars, fmt="%.2f" if max(values) < 10 else "%.1f", fontsize=8)
        ax.set_title(title)
        ax.invert_yaxis()
        ax.grid(alpha=0.3, axis="x")
    ax = axes[1, 1]
    bars = ax.barh(list(tpot), list(tpot.values()), color="#55A868")
    ax.bar_label(bars, fmt="%.1f ms", fontsize=8)
    ax.set_title(f"TPOT, {n} new tokens")
    ax.invert_yaxis()
    ax.grid(alpha=0.3, axis="x")
    gpu = torch.cuda.get_device_name(0) if use_cuda else "CPU"
    fig.suptitle(f"Stage 4: sampling, {model_name} on {gpu}")
    fig.tight_layout()
    path = os.path.join("results", "stage4_sampling.png")
    fig.savefig(path, dpi=130)
    print(f"\nPlot saved to {path}  |  all texts in results/stage4_samples.txt")


if __name__ == "__main__":
    main()
