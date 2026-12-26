# TinyServe

A small inference engine for the **Qwen2.5-0.5B-Instruct** language model, written from scratch in C++/CUDA:
no PyTorch inside the engine. It loads the weights, runs every layer with its own GPU kernels, keeps a KV cache, and
generates text greedily. Measured on a laptop RTX 3050 against Hugging Face transformers; with bf16 weights it gave the
same answers, token for token, on all 48 tested prompts.

### [Try the online demo](https://tinyserve-demo.streamlit.app/) (recorded answers played at the measured speeds, since the free website has no GPU; it may need a minute to wake up)

**Why it matters:** answering one user at a time is limited by how fast the GPU can read the weights, not by arithmetic.
This engine reaches 90% of the GPU's measured copy speed, where compiled transformers reaches about half.

<!-- numbers:start -->
| | Result (RTX 3050 laptop GPU, batch 1) |
|---|---|
| Decode speed, bf16 weights | **142 tokens/s** vs 33 for transformers with default settings and 75 with static cache + torch.compile (default) (their best of 4 runs) |
| Share of the GPU's measured memory speed used (bf16) | 90% |
| Decode speed, int8 weights | 240 tokens/s; same answer on 9 of 40 new prompts, often worded differently |
| Matches transformers fp32 (bf16 weights) | every layer to 3e-05; same greedy tokens on all 8 test prompts and on 40 of 40 new ones (up to 1,896 tokens long) |
| int8 perplexity on 100 reviews (lower is better) | 40.374 -> 40.252 |
<!-- numbers:end -->

![Demo: the same question answered by TinyServe and by transformers, with their speeds](assets/demo.jpg)

*The demo app, one run on the laptop GPU. TinyServe runs first, so its prompt
time includes the GPU waking from idle. The two answers differ slightly because transformers here computes in bf16,
while TinyServe keeps activations in fp32, as the fp32 reference does.*

Full tables: [RESULTS.md](RESULTS.md).

## What is inside

| Part | File |
|---|---|
| Weight converter: Hugging Face safetensors -> one flat file; q/k/v and gate/up matrices fused | `src/tinyserve/export.py` |
| The engine: 14 CUDA kernels, KV cache, CUDA graph, C API | `csrc/engine.cu` |
| Python wrapper (ctypes) | `src/tinyserve/engine.py` |
| Reference outputs from transformers | `src/tinyserve/reference.py` |
| Tests: every layer, greedy tokens, prompt grouping, CUDA graph, file format, claims | `tests/` |
| Second exam on 40 new prompts | `src/tinyserve/fresh.py` |
| Speed and int8 quality measurements | `src/tinyserve/bench.py`, `src/tinyserve/quality.py` |
| Live demo: chat through the engine, compare with transformers (needs the GPU) | `src/tinyserve/app.py` |
| Online page without a GPU: plays recorded answers at the measured speeds | `demo/`, `src/tinyserve/record.py` |

### How a token is made

For each of the 24 layers: RMSNorm -> one matrix-vector product for q, k and v (with bias) -> rotary position
embedding, then k and v go into the cache -> attention over the cache (grouped-query: 14 query heads share 2 key/value
heads) -> output projection added to the residual -> RMSNorm -> one product for gate and up -> SwiGLU -> down
projection added to the residual. Then a final RMSNorm, the output layer (the embedding matrix, which is shared) and
argmax.

### Design choices

- **Batch 1 decoding is limited by memory, not arithmetic**: every new token reads all ~1 GB of weights once. So the
  main kernel is a matrix-vector product where each warp owns one output row and reads it with 16-byte loads, and
  the activations sit in shared memory. Activations and the KV cache are kept in fp32 so the result matches the
  fp32 reference closely.
- **Prompt on the tensor cores**: up to 128 prompt tokens go through a `wmma` matrix multiply (64 x 128 tiles,
  double-buffered with `cp.async`). fp32 activations are split into two bf16 parts so accuracy stays close to fp32;
  prompt attention reads each cached key once per 8 tokens and 7 heads, with a running softmax.
- **Long chats**: attention for each new token is split over the cache in chunks of 64 positions across many
  blocks, then merged, so decode speed barely drops as the chat grows (see RESULTS.md).
- **CUDA graph**: the 244 kernel launches of one decode step (10 per layer, embedding, final norm, output layer and
  argmax) are recorded once and replayed, which removes the CPU launch cost; the next token never leaves the GPU
  until it is read back.
- **int8 weights** (optional): each weight row is stored as int8 with one fp32 scale, halving the bytes read per
  token. Quality is measured, not assumed.

## Run it

Needs an NVIDIA GPU (built for RTX 30xx, `sm_86`; set `ARCH` for others), Ubuntu 24.04 (WSL2 or Linux; the CUDA 13.0 headers clash with later
releases), g++ and Python 3.12.

```bash
git clone https://github.com/Pankaj837/tinyserve && cd tinyserve
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install nvidia-cuda-nvcc==13.0.88 nvidia-cuda-crt==13.0.88 nvidia-nvvm==13.0.88 nvidia-cuda-cccl==13.0.85
bash setup/run_all.sh          # build, export weights (~1 GB), reference, tests, quality, speed
streamlit run src/tinyserve/app.py     # the live demo: type anything
```

```python
from transformers import AutoTokenizer
from src.tinyserve.engine import Engine
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
ids = tok.apply_chat_template([{"role": "user", "content": "What is a KV cache?"}],
                              add_generation_prompt=True, return_dict=False)
out, prompt_ms, decode_ms = Engine().generate(ids, 128)
print(tok.decode(out))
```

## Limits

- Batch 1 and greedy decoding only; no sampling, no serving of many users at once.
- One model shape (Qwen2.5-0.5B) is built in; other models need code changes.
- **Long prompts are slower than in transformers**: 107 ms against 52 ms (its best run) for 512 tokens. The `wmma` kernel is
  simple and does twice the work to keep fp32 accuracy; the token-by-token part is where TinyServe is fastest.
- int8 mode reads half the bytes per token but also keeps the bf16 weights loaded, so it needs more GPU memory, not less.
- Compared only with transformers, not with llama.cpp or vLLM.
- The GPU tests run on my laptop; GitHub's machines have no GPU, so there the engine is only compiled.
- Measured on one laptop GPU; numbers on other GPUs will differ.

## Credits

Model: [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) (Apache 2.0). Reference outputs
and tokenizer: Hugging Face transformers. Perplexity text: the amazon_polarity test split.

## License

MIT (code). The model weights keep their own license.
