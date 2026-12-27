"""
Stage 6 experiment: what does quantization cost in quality, and what does it buy?

No changes needed in this file.

    python -m benchmarks.stage6_quantization
    python -m benchmarks.stage6_quantization --max-tokens 8192     # quicker

For each variant (bf16, int8, int4 per-channel, int4 group 64, int4 group 32):
  - weight memory (as stored) and GPU memory after loading
  - mean relative error of the quantized weight matrices
  - perplexity on WikiText-2 (test split), first --max-tokens tokens
  - TPOT at batch 1 (128 new tokens) and peak memory
  - a greedy sample

WikiText-2 is downloaded with the `datasets` package the first time. Without
internet, pass --text-file some_text.txt instead.

Outputs (in results/): stage6_quantization.csv, stage6_samples.txt, stage6_quantization.png
"""

import argparse
import csv
import gc
import os

import torch

from benchmarks.bench import benchmark, compute_metrics, measure_peak_memory_mb
from engine.cached import CachedModel, generate_cached
from engine.evaluation import perplexity
from engine.quantization import QuantWeight, quantization_error
from engine.quantized_model import LINEAR_KEYS, QuantizedModel

PROMPT = "The history of computing began with mechanical calculators, and"
VARIANTS = [
    ("bf16", None, None),
    ("int8", 8, None),
    ("int4 per-channel", 4, None),
    ("int4 group 64", 4, 64),
    ("int4 group 32", 4, 32),
]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=os.path.join("models", "SmolLM2-135M"))
    p.add_argument("--max-tokens", type=int, default=32768, help="WikiText tokens used for perplexity")
    p.add_argument("--window", type=int, default=512)
    p.add_argument("--metric-tokens", type=int, default=128)
    p.add_argument("--text-file", default=None, help="use this text instead of WikiText-2")
    return p.parse_args()


def load_text(args):
    if args.text_file:
        with open(args.text_file, encoding="utf-8") as f:
            return f.read(), os.path.basename(args.text_file)
    from datasets import load_dataset
    for name in ("Salesforce/wikitext", "wikitext"):
        try:
            ds = load_dataset(name, "wikitext-2-raw-v1", split="test")
            return "\n\n".join(ds["text"]), "WikiText-2 test"
        except Exception as e:  # try the next name
            last = e
    raise SystemExit(f"Could not load WikiText-2 ({last}). Pass --text-file instead.")


def plain_bytes(model):
    total = model.embed.numel() * model.embed.element_size() + model.final_norm.numel() * model.final_norm.element_size()
    for layer in model.layers:
        total += sum(t.numel() * t.element_size() for t in layer.values())
    return total


def mean_weight_error(qmodel, base_layers):
    errs = [quantization_error(base[k], q[k].dequantize())
            for q, base in zip(qmodel.layers, base_layers) for k in LINEAR_KEYS if isinstance(q[k], QuantWeight)]
    return sum(errs) / len(errs)


def main():
    args = parse_args()
    use_cuda = torch.cuda.is_available()
    device = "cuda" if use_cuda else "cpu"
    dtype = torch.bfloat16 if use_cuda else torch.float32
    if use_cuda:
        torch.cuda.set_per_process_memory_fraction(0.9)

    from transformers import AutoTokenizer

    model_name = os.path.basename(os.path.normpath(args.model))
    tok = AutoTokenizer.from_pretrained(args.model)
    text, text_name = load_text(args)
    ids = tok(text, return_tensors="pt")["input_ids"][0][: args.max_tokens]
    prompt_ids = tok([PROMPT], return_tensors="pt")["input_ids"].to(device)
    print(f"{model_name} on {device} ({dtype}) | perplexity on {ids.numel():,} tokens of {text_name}, window {args.window}")

    base_layers = [{k: v.clone() for k, v in layer.items()} for layer in CachedModel(args.model, device=device, dtype=dtype).layers]
    gc.collect()
    if use_cuda:
        torch.cuda.empty_cache()

    rows, samples = [], []
    n = args.metric_tokens
    for name, bits, group in VARIANTS:
        print(f"\n[{name}]")
        if use_cuda:
            torch.cuda.empty_cache()
            before = torch.cuda.memory_allocated()
        model = CachedModel(args.model, device=device, dtype=dtype) if bits is None else \
            QuantizedModel(args.model, device=device, dtype=dtype, bits=bits, group_size=group)
        gc.collect()
        loaded_mb = (torch.cuda.memory_allocated() - before) / 2**20 if use_cuda else float("nan")
        stored_mb = (plain_bytes(model) if bits is None else model.weight_bytes()) / 2**20
        err = 0.0 if bits is None else mean_weight_error(model, base_layers)

        ppl = perplexity(model, ids, window=args.window)

        t_first = benchmark(lambda: generate_cached(model, prompt_ids, 1), warmup=2, repeats=5, use_cuda=use_cuda)
        t_total = benchmark(lambda: generate_cached(model, prompt_ids, n), warmup=1, repeats=3, use_cuda=use_cuda)
        m = compute_metrics(t_first, t_total, n, 1)
        peak = measure_peak_memory_mb(lambda: generate_cached(model, prompt_ids, n)) if use_cuda else float("nan")

        out = generate_cached(model, prompt_ids, 40)
        samples.append((name, tok.decode(out[0], skip_special_tokens=True)))
        rows.append((name, stored_mb, loaded_mb, err, ppl, m["ttft_ms"], m["tpot_ms"], peak))
        print(f"    weights {stored_mb:7.1f} MB stored ({loaded_mb:7.1f} MB on GPU) | weight error {err:.4f} | "
              f"perplexity {ppl:8.3f} | TPOT {m['tpot_ms']:6.2f} ms | peak {peak:7.1f} MB")

        del model
        gc.collect()

    base_ppl = rows[0][4]
    print("\n    Perplexity change vs bf16:")
    for r in rows[1:]:
        print(f"    {r[0]:18s} {r[4] - base_ppl:+8.3f}  ({(r[4] / base_ppl - 1) * 100:+.1f}%)")

    print("\n    Greedy samples:")
    for name, text_out in samples:
        short = text_out.replace("\n", " ")
        print(f"    [{name}] {short[:200]}{'...' if len(short) > 200 else ''}")

    os.makedirs("results", exist_ok=True)
    with open(os.path.join("results", "stage6_quantization.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["variant", "stored_mb", "gpu_mb", "weight_error", "perplexity", "ttft_ms", "tpot_ms", "peak_mb"])
        w.writerows((r[0], *[round(x, 4) for x in r[1:]]) for r in rows)
    with open(os.path.join("results", "stage6_samples.txt"), "w", encoding="utf-8") as f:
        for name, text_out in samples:
            f.write(f"=== {name} ===\n{text_out}\n\n")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\nmatplotlib not installed; skipping the plot.")
        return

    names = [r[0] for r in rows]
    colors = ["#4C72B0", "#55A868", "#C44E52", "#DD8452", "#8172B3"][: len(rows)]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    panels = [
        (axes[0, 0], [r[1] for r in rows], "Weights as stored (MB)", "%.0f"),
        (axes[0, 1], [r[4] for r in rows], f"Perplexity on {text_name} (lower is better)", "%.2f"),
        (axes[1, 0], [r[3] for r in rows], "Mean relative error of the weight matrices", "%.4f"),
        (axes[1, 1], [r[6] for r in rows], f"TPOT, batch 1, {n} tokens (ms)", "%.1f"),
    ]
    for ax, values, title, fmt in panels:
        bars = ax.bar(names, values, color=colors)
        ax.bar_label(bars, fmt=fmt, fontsize=8)
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=20)
        ax.grid(alpha=0.3, axis="y")
    axes[0, 1].set_ylim(bottom=min(r[4] for r in rows) * 0.9)
    gpu = torch.cuda.get_device_name(0) if use_cuda else "CPU"
    fig.suptitle(f"Stage 6: quantization, {model_name} on {gpu}")
    fig.tight_layout()
    path = os.path.join("results", "stage6_quantization.png")
    fig.savefig(path, dpi=130)
    print(f"\nPlot saved to {path}")


if __name__ == "__main__":
    main()
