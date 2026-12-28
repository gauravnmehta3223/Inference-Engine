"""
Stage 7 experiment: does speculative decoding speed things up on this GPU?

No changes needed in this file. It needs a target model that shares the draft
model's tokenizer. Download it once:

    hf download HuggingFaceTB/SmolLM2-360M --local-dir models/SmolLM2-360M

    python -m benchmarks.stage7_speculative
    python -m benchmarks.stage7_speculative --new-tokens 64 --ks 4     # quicker

For three prompts (prose, a list to repeat, code), it compares
  - the target alone (generate_cached)
  - speculative decoding with the 135M model as the drafter, for each k
  - speculative decoding with the n-gram drafter, for each k
and reports tokens/s, speedup, how many draft tokens were accepted, tokens per
target forward pass, and whether the output matches the target alone.

Outputs (in results/): stage7_speculative.csv, stage7_speculative.png
"""

import argparse
import csv
import os

import torch

from benchmarks.bench import benchmark
from engine.cached import CachedModel, generate_cached
from engine.drafters import ModelDrafter, NgramDrafter
from engine.speculative import generate_speculative

PROMPTS = {
    "prose": "The history of computing began with mechanical calculators, and",
    "list": "Fruits: apple, banana, cherry, date, elderberry, fig, grape, honeydew.\n"
            "The same list again: apple, banana,",
    "code": "def add(a, b):\n    return a + b\n\n\ndef subtract(a, b):\n    return a - b\n\n\ndef multiply(a, b):\n",
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--target", default=os.path.join("models", "SmolLM2-360M"))
    p.add_argument("--draft", default=os.path.join("models", "SmolLM2-135M"))
    p.add_argument("--new-tokens", type=int, default=128)
    p.add_argument("--ks", type=int, nargs="+", default=[2, 4, 8])
    return p.parse_args()


def first_difference(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None


def main():
    args = parse_args()
    if not os.path.isdir(args.target):
        raise SystemExit(f"{args.target} not found. Download it with:\n"
                         f"    hf download HuggingFaceTB/SmolLM2-360M --local-dir {args.target}")
    use_cuda = torch.cuda.is_available()
    device = "cuda" if use_cuda else "cpu"
    dtype = torch.bfloat16 if use_cuda else torch.float32
    if use_cuda:
        torch.cuda.set_per_process_memory_fraction(0.9)

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.target)
    target = CachedModel(args.target, device=device, dtype=dtype)
    draft = CachedModel(args.draft, device=device, dtype=dtype)
    n = args.new_tokens
    tname, dname = os.path.basename(os.path.normpath(args.target)), os.path.basename(os.path.normpath(args.draft))
    print(f"target {tname} ({target.cfg.num_hidden_layers} layers) | draft {dname} ({draft.cfg.num_hidden_layers} layers) | "
          f"{device} ({dtype}) | {n} new tokens")

    p0 = tok([PROMPTS["prose"]], return_tensors="pt")["input_ids"].to(device)
    t_target = benchmark(lambda: generate_cached(target, p0, n), warmup=1, repeats=3, use_cuda=use_cuda)
    t_draft = benchmark(lambda: generate_cached(draft, p0, n), warmup=1, repeats=3, use_cuda=use_cuda)
    print(f"\nPer token: target {t_target / n * 1000:.1f} ms, draft {t_draft / n * 1000:.1f} ms "
          f"(the draft costs {t_draft / t_target:.0%} of the target)")

    rows = []
    for pname, text in PROMPTS.items():
        ids = tok([text], return_tensors="pt")["input_ids"].to(device)
        base_out = generate_cached(target, ids, n)
        base_t = benchmark(lambda: generate_cached(target, ids, n), warmup=1, repeats=3, use_cuda=use_cuda)
        rows.append((pname, "target alone", 0, n / base_t, 1.0, float("nan"), 1.0, "yes"))
        print(f"\n[{pname}] target alone: {n / base_t:6.1f} tokens/s")

        for kind in ("model", "ngram"):
            for k in args.ks:
                make = (lambda: ModelDrafter(draft)) if kind == "model" else (lambda: NgramDrafter(3))
                stats = {}
                out = generate_speculative(target, make(), ids, n, k=k, stats=stats)
                t = benchmark(lambda: generate_speculative(target, make(), ids, n, k=k), warmup=1, repeats=3, use_cuda=use_cuda)
                diff = first_difference(out[0].tolist(), base_out[0].tolist())
                match = "yes" if diff is None else f"first {diff - ids.shape[1]} tokens"
                acc = stats["accepted"] / stats["proposed"] if stats["proposed"] else 0.0
                per_fwd = (out.shape[1] - ids.shape[1]) / stats["target_forwards"]
                label = f"{'draft model' if kind == 'model' else 'n-gram'} k={k}"
                rows.append((pname, label, k, n / t, base_t / t, acc, per_fwd, match))
                print(f"    {label:16s} {n / t:6.1f} tokens/s | {base_t / t:4.2f}x | accepted {acc:5.1%} | "
                      f"{per_fwd:4.2f} tokens per target forward | same output: {match}")

    os.makedirs("results", exist_ok=True)
    with open(os.path.join("results", "stage7_speculative.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["prompt", "method", "k", "tokens_per_s", "speedup", "acceptance", "tokens_per_target_forward", "same_output"])
        for prompt, method, k, tps, speedup, acc, per_fwd, match in rows:
            w.writerow([prompt, method, k, round(tps, 2), round(speedup, 3),
                        "" if acc != acc else round(acc, 3), round(per_fwd, 3), match])

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\nmatplotlib not installed; skipping the plot.")
        return

    methods = list(dict.fromkeys(r[1] for r in rows))
    prompts = list(PROMPTS)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    width = 0.8 / len(methods)
    for i, m in enumerate(methods):
        vals = [next(r[4] for r in rows if r[0] == p and r[1] == m) for p in prompts]
        axes[0].bar([j + i * width for j in range(len(prompts))], vals, width, label=m, color=f"C{i}")
        if m != "target alone":
            acc = [next(r[5] for r in rows if r[0] == p and r[1] == m) * 100 for p in prompts]
            axes[1].bar([j + i * width for j in range(len(prompts))], acc, width, label=m, color=f"C{i}")
    for ax, title, ylabel in ((axes[0], "Speedup vs. the target alone", "speedup (×)"),
                              (axes[1], "Draft tokens accepted", "%")):
        ax.set_xticks([j + 0.4 - width / 2 for j in range(len(prompts))])
        ax.set_xticklabels(prompts)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3, axis="y")
    axes[0].axhline(1, color="black", lw=1)
    axes[0].legend(fontsize=8, ncol=2)
    gpu = torch.cuda.get_device_name(0) if use_cuda else "CPU"
    fig.suptitle(f"Stage 7: speculative decoding, target {tname}, draft {dname}, on {gpu}")
    fig.tight_layout()
    path = os.path.join("results", "stage7_speculative.png")
    fig.savefig(path, dpi=130)
    print(f"\nPlot saved to {path}")


if __name__ == "__main__":
    main()
