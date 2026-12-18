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
| transformers, bf16 (eager) | 22 | 49 ms |
| TinyServe, bf16 weights | 130 | 132 ms |
| TinyServe, bf16 weights + CUDA graph | 138 | 133 ms |
| TinyServe, int8 weights + CUDA graph | 231 | 116 ms |
| transformers, bf16, static cache + torch.compile (default) | 50 | 25 ms |

`torch.compile` attempts that failed on this machine: mode reduce-overhead: exit code -11 (segmentation fault inside torch.compile)

**Where TinyServe is slower:** the time to the first token (133 ms vs 49 ms for
transformers eager and 25 ms with torch.compile). transformers runs the whole prompt through
tensor-core matrix multiplication; TinyServe runs it through its matrix-vector kernel in groups of up to 16 tokens, which
reads each weight once per group but leaves most of the GPU's arithmetic unused. A tiled matrix-multiply kernel for the
prompt is the obvious next step.

GPU state when the run started / ended: `NVIDIA GeForce RTX 3050 6GB Laptop GPU, 0 %, 0 MiB` / `NVIDIA GeForce RTX 3050 6GB Laptop GPU, 75 %, 129 MiB`.

**How close to the limit?** At batch 1 every new token must read all the weights once, so speed is capped by memory
speed. A plain GPU memory copy here reaches 155 GB/s (measured, 156 GB/s after the run).
Reading 0.988 GB of bf16 weights per token, TinyServe moves 136 GB/s
(88% of that copy speed); with int8 (0.496 GB per token) 115 GB/s
(74%). The ceiling for bf16 weights is therefore about 157 tokens/s on this GPU.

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
