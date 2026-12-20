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
| transformers, bf16 (eager) | 33 | 32 ms |
| TinyServe, bf16 weights | 133 | 29 ms |
| TinyServe, bf16 weights + CUDA graph | 138 | 29 ms |
| TinyServe, int8 weights + CUDA graph | 231 | 25 ms |
| transformers, bf16, static cache + torch.compile (default) | 74 | 21 ms |

`torch.compile` attempts that failed on this machine: mode reduce-overhead: exit code -11 (segmentation fault inside torch.compile)

transformers' token-by-token speed is limited by Python launching each GPU step, so it depends on how fast the laptop's
CPU is running: an earlier idle run gave 22 (eager) and 50 (torch.compile) tokens/s, while TinyServe gave 138 both
times. The table shows the latest run, which is the less flattering one for TinyServe.

**Prompt processing (512-token prompt, time to the first new token):**

| Setup | First token |
|---|---|
| TinyServe, tiled matrix multiply | 245 ms |
| TinyServe, grouped matrix-vector | 1793 ms |
| transformers, bf16 (eager) | 52 ms |

The prompt runs through a tiled fp32 matrix-multiply kernel (64 x 64 tiles), 7.3x faster than the
matrix-vector kernel used before; transformers is still 4.7x faster here. transformers uses tensor cores (bf16) for the prompt and TinyServe does
not yet, so that is the next step for long prompts.

GPU state when the run started / ended: `NVIDIA GeForce RTX 3050 6GB Laptop GPU, 0 %, 0 MiB` / `NVIDIA GeForce RTX 3050 6GB Laptop GPU, 78 %, 131 MiB`.

**How close to the limit?** At batch 1 every new token must read all the weights once, so speed is capped by memory
speed. A plain GPU memory copy here reaches 156 GB/s (measured, 156 GB/s after the run).
Reading 0.988 GB of bf16 weights per token, TinyServe moves 137 GB/s
(88% of that copy speed); with int8 (0.496 GB per token) 115 GB/s
(74%). The ceiling for bf16 weights is therefore about 158 tokens/s on this GPU.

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
