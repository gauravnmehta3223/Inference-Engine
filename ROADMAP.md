# Inference Engine — Roadmap

A from-scratch LLM inference engine, built one optimization at a time and benchmarked at every stage.

**Hardware:** NVIDIA RTX 4060 Laptop GPU, 8 GB VRAM (~256 GB/s memory bandwidth), Windows
**Models:** SmolLM2-135M (development) → Qwen2.5-0.5B / SmolLM2-360M (benchmarks) → Qwen2.5-1.5B (quantization, final comparison)

## Stages

- [x] **Stage 0 — Benchmark harness**
  Measure TTFT, TPOT, throughput and peak VRAM, with warm-up, `torch.cuda.synchronize()` and median of repeated runs. Record a Hugging Face `generate()` baseline.

- [x] **Stage 1 — Forward pass from scratch**
  Implement embeddings → transformer blocks (RMSNorm, RoPE, grouped-query attention, MLP) → logits. Match Hugging Face's logits within a small tolerance.
  *Concept: what the model actually computes.*

- [x] **Stage 2 — Naive generation loop**
  Re-run the full sequence every step. Plot time per token against sequence length.
  *Concept: why naive generation scales quadratically.*

- [x] **Stage 3 — KV cache**
  Cache each layer's keys and values; process only the newest token per decode step.
  *Concept: prefill vs. decode, and KV cache memory as the bottleneck.*

- [x] **Stage 4 — Sampling**
  Greedy, temperature, top-k, top-p, repetition penalty.
  *Concept: decoding strategy changes output without changing the model.*

- [x] **Stage 5 — Batching**
  Static batching (padding + attention masks), then continuous batching.
  *Concept: the throughput–latency trade-off; the core idea behind vLLM and TGI.*

- [ ] **Stage 6 — Quantization**
  int8, then int4. Measure size, speed and perplexity.
  *Concept: why deployed models are quantized, and what it costs in quality.*

- [ ] **Stage 7 — Speculative decoding** *(stretch)*
  A small draft model proposes tokens; the main model verifies them in one forward pass.
  *Concept: faster generation with identical output.*

- [ ] **Stage 8 — Serving**
  FastAPI endpoint with streaming, a concurrent load test, latency vs. concurrent users.
  *Concept: production readiness, not just benchmark speed.*

- [ ] **Final — Compare**
  Run the same model in llama.cpp and vLLM (via WSL2); compare numbers and read how they implement each stage.

## Results

Numbers from different sessions can differ by 10–30 ms (GPU clock changes), so compare rows measured in the same run.

| Stage | Model | Batch | TTFT (ms) | TPOT (ms) | Tokens/s | Peak VRAM (MB) | Notes |
|---|---|---|---|---|---|---|---|
| 0 — HF baseline | SmolLM2-135M | 1 | 43.3 | 37.8 | 26.4 | 269.2 | launch-bound; ~3% of the bandwidth limit |
| 0 — HF baseline | Qwen2.5-0.5B | 1 | 58.6 | 55.7 | 18.0 | 964.4 | 3.7× the weights, only 1.47× the TPOT: overhead-bound |
| 2 — naive loop | SmolLM2-135M | 1 | 69.1 | 66.5 | 15.0 | 294.5 | no cache; step time flat to T≈1024, then ~T² (4096: 1048 ms/step) |
| 3 — naive (same run) | SmolLM2-135M | 1 | 41.6 | 37.7 | 26.5 | 294.5 | re-measured in the Stage 3 session for a fair comparison |
| 3 — KV cache (static) | SmolLM2-135M | 1 | 51.3 | 37.4 | 26.6 | 273.6 | no speedup at 128 tokens (overhead-bound); decode ~36–40 ms flat to 2,048 vs ~280 ms naive |
| 3 — KV cache (concat) | SmolLM2-135M | 1 | 42.3 | 34.9 | 28.6 | 272.1 | same model, `torch.cat` cache; memory grows in 2 MB steps |
| 4 — greedy (same run) | SmolLM2-135M | 1 | — | 41.6 | 24.1 | — | measured first; likely clock ramp-up (an earlier run was ~60 ms throughout) |
| 4 — T=0.8, top-p 0.95, rep 1.1 | SmolLM2-135M | 1 | — | 36.4 | 27.5 | — | best quality; sampling overhead below the noise |
| 5 — static batching | SmolLM2-135M | 1 | — | 26.3 | 38.0 | 273.6 | batch 1, same run |
| 5 — static batching | SmolLM2-135M | 64 | — | 30.9 | 2068.3 | 501.1 | 54× throughput; still overhead-bound |
| 5 — continuous (8 slots) | SmolLM2-135M | 8 | — | — | 198.7 | — | 1.23× static on mixed lengths; slot use 87% vs 61% |

## Notes

- Per-step time is flat up to T≈1024 (overhead-bound), then grows ~T² (attention).
- GPU clock follows utilization: ~600–1300 MHz when overhead-bound, 2505 MHz when busy. "Prefer maximum performance" did not prevent it.
- On Windows, PyTorch's memory cache can grow past the GPU's memory (WDDM spills to system RAM). `torch.cuda.set_per_process_memory_fraction(0.9)` makes it release the cache at the limit.
- The KV cache doesn't reduce kernel launches, so it gives no speedup at short lengths on this GPU; its benefit grows with context length.
- Sampling: greedy has the lowest perplexity (2.0) but loops; T=1.5 gives word salad driven by the random seed; top-k/top-p remove the long tail.
- Batching: 54× throughput at batch 64 with only +18% step time; the KV cache grows linearly with batch × length and limits batch size for long sequences.
- Possible extensions: CUDA graphs for decode steps; Qwen2.5 support (Q/K/V biases).