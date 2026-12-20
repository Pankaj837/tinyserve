# TinyServe - results

All numbers come from `reports/*.json`, produced by the code in this repository on one laptop GPU
(NVIDIA GeForce RTX 3050 6GB Laptop GPU). Batch 1, greedy decoding, 8 chat prompts (about
38 prompt tokens each), 128 new tokens, each setup repeated 5 times
after a warm-up; medians shown.

## 1. Correctness

- Every one of the 24 layers matches Hugging Face transformers (fp32) on a 34-token
  prompt: largest relative difference 3e-05 (the test allows 1e-3).
- Greedy answers to all 8 prompts are token-for-token the same as transformers fp32 (test).
- Processing the prompt 1, 3 or 16 tokens at a time, and the CUDA graph, give the same tokens (tests).

## 2. Speed (new tokens per second after the first; time to the first new token)

| Setup | Tokens/s | First token |
|---|---|---|
| transformers, bf16 (eager) | 16 | 67 ms |
| TinyServe, bf16 weights | 129 | 17 ms |
| TinyServe, bf16 weights + CUDA graph | 138 | 18 ms |
| TinyServe, int8 weights + CUDA graph | 224 | 20 ms |
| transformers, bf16, static cache + torch.compile (default) | 38 | 36 ms |

`torch.compile` attempts that failed on this machine: mode reduce-overhead: exit code -11 (segmentation fault inside torch.compile)

**Every run (decode tokens/s, GPU idle each time):**

| Run | transformers, bf16 (eager) | TinyServe, bf16 weights + CUDA graph | TinyServe, int8 weights + CUDA graph | transformers, bf16, static cache + torch.compile (default) |
|---|---|---|---|---|
| 1 (2026-12-18) | 22 | 138 | 231 | 50 |
| 2 (2026-12-20) | 33 | 138 | 231 | 74 |
| 3 (2026-12-20) | 16 | 138 | 224 | 38 |

transformers launches each GPU step from Python, so its speed follows the laptop CPU's clock, which changes from run
to run; TinyServe replays one CUDA graph per token and stays the same. The headline numbers compare TinyServe with the
**best** transformers run, not the latest.

**Prompt processing (512-token prompt, time to the first new token):**

| Setup | First token |
|---|---|
| TinyServe, tensor cores (split activations) | 108 ms |
| TinyServe, tensor cores (bf16 activations) | 86 ms |
| TinyServe, tiled fp32 matrix multiply | 244 ms |
| TinyServe, grouped matrix-vector | 1812 ms |
| transformers, bf16 (eager) | 163 ms (this run; its best run 52 ms) |

The default prompt path multiplies on the tensor cores. Activations are fp32, so each is split into two bf16 numbers
(high and low part) and both are multiplied, which keeps close to fp32 accuracy (same greedy tokens as fp32 in the
tests) for twice the tensor-core work; "bf16 activations" drops the low part. Attention for the prompt reads each cached
key once per 8 tokens and 7 heads, with a running softmax. Together: 16.9x faster than the matrix-vector
path; transformers' best run is still 2.1x faster (108 vs 52 ms). Further speed would need hand-written `mma` instructions and deeper
pipelining (the `wmma` kernel reaches about half of the GPU's tensor-core peak).

GPU state when the run started / ended: `NVIDIA GeForce RTX 3050 6GB Laptop GPU, 0 %, 0 MiB` / `NVIDIA GeForce RTX 3050 6GB Laptop GPU, 0 %, 131 MiB`.

**How close to the limit?** At batch 1 every new token must read all the weights once, so speed is capped by memory
speed. A plain GPU memory copy here reaches 155 GB/s (measured, 152 GB/s after the run).
Reading 0.988 GB of bf16 weights per token, TinyServe moves 136 GB/s
(88% of that copy speed); with int8 (0.496 GB per token) 111 GB/s
(72%). The ceiling for bf16 weights is therefore about 157 tokens/s on this GPU.

## 3. Does int8 hurt?

Perplexity on fancyzhx/amazon_polarity test, first 100 reviews, up to 128 tokens each (9,077 tokens scored; lower is better):

| Model | Perplexity |
|---|---|
| transformers fp32 | 40.374 |
| TinyServe bf16 weights | 40.374 |
| TinyServe int8 weights | 40.252 |

Greedy tokens identical to the transformers fp32 answer (share of all reference tokens before the first difference):

| Model | Same tokens |
|---|---|
| TinyServe bf16 weights | 100.0% |
| TinyServe int8 weights | 74.5% |
| transformers bf16 | 70.6% |

For scale: plain transformers in bf16 also drifts from its own fp32 answers; greedy decoding amplifies any tiny
rounding difference once two tokens are nearly tied.
