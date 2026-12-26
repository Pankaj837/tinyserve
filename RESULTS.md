# TinyServe - results

All numbers come from `reports/*.json`, produced by the code in this repository on one laptop GPU
(NVIDIA GeForce RTX 3050 6GB Laptop GPU). Batch 1, greedy decoding, 8 chat prompts (about
38 prompt tokens each), 128 new tokens, each setup repeated 5 times
after a warm-up; medians shown.

## 1. Correctness

- Every one of the 24 layers matches Hugging Face transformers (fp32) on a 34-token
  prompt, fed one token at a time: largest difference 3e-05 of the largest value in that layer's output
  (the test allows 1e-3).
- Greedy answers to all 8 prompts are token-for-token the same as transformers fp32, 64 new tokens each (test).
- Processing the prompt 1, 3, 16 or 128 tokens at a time (24 new tokens), and the CUDA graph on or off (32), give the same
  tokens on 3 prompts (tests).

### 40 prompts it had never seen

Written after the engine was final: questions, code, maths, eight other languages, emoji and odd spacing, chats with several turns,
and long prompts up to 1,896 tokens. Up to 128 new tokens each, 3,279 in all, compared with transformers fp32:

| Setup | Answers identical | Tokens before the first difference |
|---|---|---|
| transformers bf16 | 15 of 40 | 46.3% |
| TinyServe bf16 weights | 40 of 40 | 100.0% |
| TinyServe int8 weights | 9 of 40 | 37.2% |

Every difference starts where the reference's two best next tokens are almost tied (score gap at most 0.22), so a very
small numerical difference decides. That is why transformers in bf16 leaves its own fp32 answer, and why int8 answers are often worded differently even though
perplexity on 100 other reviews does not move (38.593 for bf16 weights, 38.587 for int8, 38.593 for transformers fp32).

## 2. Speed (new tokens per second after the first; time to the first new token)

| Setup | Tokens/s | First token |
|---|---|---|
| transformers, bf16 (default settings) | 32 | 31 ms |
| TinyServe, bf16 weights | 135 | 17 ms |
| TinyServe, bf16 weights + CUDA graph | 142 | 17 ms |
| TinyServe, int8 weights + CUDA graph | 240 | 18 ms |
| transformers, bf16, static cache + torch.compile (default) | 75 | 20 ms |

`torch.compile` attempts that failed on this machine: mode reduce-overhead: exit code -11 (segmentation fault inside torch.compile)

**Every run (decode tokens/s):**

| Run | transformers, bf16 (default settings) | TinyServe, bf16 weights + CUDA graph | TinyServe, int8 weights + CUDA graph | transformers, bf16, static cache + torch.compile (default) |
|---|---|---|---|---|
| 1 (2026-12-18) | 22 | 138 | 231 | 50 |
| 2 (2026-12-20) | 33 | 138 | 231 | 74 |
| 3 (2026-12-20) | 16 | 138 | 224 | 38 |
| 4 (2026-12-20) | 32 | 142 | 240 | 75 |

transformers launches each GPU step from Python, so its speed probably follows the laptop CPU's clock (not recorded);
TinyServe replays one CUDA graph per token and barely moves. The engine's own code also changed a little between runs.
The headline numbers compare TinyServe with the
**best** transformers run, not the latest.

The two first-token columns are not timed the same way: TinyServe's is GPU time between two CUDA events inside the
engine, while transformers' is the wall-clock time of a whole one-token `generate` call, Python set-up included. So
the first-token gap favours TinyServe somewhat; the tokens/s columns are measured alike.

**Prompt processing (512-token prompt, time to the first new token):**

| Setup | First token |
|---|---|
| TinyServe, tensor cores (split activations) | 107 ms |
| TinyServe, tensor cores (bf16 activations) | 86 ms |
| TinyServe, tiled fp32 matrix multiply | 248 ms |
| TinyServe, grouped matrix-vector | 1806 ms |
| transformers, bf16 (default settings) | 84 ms (this run; its best run 52 ms) |

The default prompt path multiplies on the tensor cores. Activations are fp32, so each is split into two bf16 numbers
(high and low part) and both are multiplied, which keeps close to fp32 accuracy (same greedy tokens as fp32 in the
tests) for twice the tensor-core work; "bf16 activations" drops the low part. Attention for the prompt reads each cached
key once per 8 tokens and 7 heads, with a running softmax. Together: 16.9x faster than the matrix-vector
path; transformers' best run is still 2.0x faster (107 vs 52 ms). Further speed would need hand-written `mma` instructions and deeper
pipelining.

**Long chats (decode speed after a 1536-token prompt):** 135 tokens/s with the new-token attention split over
the cache in chunks of 64 positions (many blocks, each key read once for the 7 heads that share it), vs 90 tokens/s
with one block per head.

GPU state when the run started / ended: `NVIDIA GeForce RTX 3050 6GB Laptop GPU, 0 %, 0 MiB` / `NVIDIA GeForce RTX 3050 6GB Laptop GPU, 90 %, 131 MiB`.

**How close to the limit?** At batch 1 every new token must read all the weights once, so speed is capped by memory
speed. A plain GPU memory copy here reaches 155 GB/s (measured, 156 GB/s after the run).
Reading 0.988 GB of bf16 weights per token, TinyServe moves 140 GB/s
(90% of that copy speed); with int8 (0.496 GB per token) 119 GB/s
(77%). At copy speed, bf16 weights would allow about 157 tokens/s.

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
