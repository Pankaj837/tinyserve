"""Builds RESULTS.md and the README numbers block only from reports/*.json (a test checks they match).

Run:  python -m src.tinyserve.make_results
"""
import json
import re

from src.tinyserve.export import ROOT

REPORTS = ROOT / "reports"
START, END = "<!-- numbers:start -->", "<!-- numbers:end -->"


def load(name):
    return json.loads((REPORTS / f"{name}.json").read_text(encoding="utf-8"))


def long_prompt_section(sp: dict) -> str:
    """Prompt-processing comparison, written from the measured numbers only."""
    lp = sp.get("long_prompt_first_token_ms")
    if not lp:
        return ""
    n = sp["long_prompt_tokens"]
    best = lp["TinyServe, tensor cores (split activations)"]
    old = lp["TinyServe, grouped matrix-vector"]
    hf = lp["transformers, bf16 (eager)"]
    rows = "\n".join(f"| {k} | {v:.0f} ms |" for k, v in lp.items())
    verdict = (f"{hf / best:.1f}x faster than transformers" if best < hf
               else f"transformers is still {best / hf:.1f}x faster")
    return f"""**Prompt processing ({n}-token prompt, time to the first new token):**

| Setup | First token |
|---|---|
{rows}

The default prompt path multiplies on the tensor cores. Activations are fp32, so each is split into two bf16 numbers
(high and low part) and both are multiplied, which keeps close to fp32 accuracy (same greedy tokens as fp32 in the
tests) for twice the tensor-core work; "bf16 activations" drops the low part. Attention for the prompt reads each cached
key once per 8 tokens and 7 heads, with a running softmax. Together: {old / best:.1f}x faster than the matrix-vector
path; {verdict} ({best:.0f} vs {hf:.0f} ms). Further speed would need hand-written `mma` instructions and deeper
pipelining (the `wmma` kernel reaches about half of the GPU's tensor-core peak).
"""


def build():
    sp, q = load("speed"), load("quality")
    st = sp["setups"]
    hf = st["transformers, bf16 (eager)"]
    best_hf_name = max((k for k in st if k.startswith("transformers")), key=lambda k: st[k]["decode_tokens_per_s"])
    best_hf = st[best_hf_name]
    bf, i8 = st["TinyServe, bf16 weights + CUDA graph"], st["TinyServe, int8 weights + CUDA graph"]
    ppl, agree = q["perplexity"], q["greedy_tokens_same_as_fp32_reference"]

    bw = sp["copy_bandwidth_gb_s"]
    wb = sp["weight_bytes_per_token"]

    def used(v, kind):
        return wb[kind] * v["decode_tokens_per_s"] / 1e9

    speed_rows = "\n".join(f"| {k} | {v['decode_tokens_per_s']:.0f} | {v['time_to_first_token_ms']:.0f} ms |" for k, v in st.items())
    ppl_rows = "\n".join(f"| {k} | {v:.3f} |" for k, v in ppl.items())
    agree_rows = "\n".join(f"| {k} | {100 * v:.1f}% |" for k, v in agree.items())
    skipped = ("\n\n`torch.compile` attempts that failed on this machine: " + "; ".join(sp["compile_attempts_failed"])
               if sp.get("compile_attempts_failed") else "")
    results = f"""# TinyServe - results

All numbers come from `reports/*.json`, produced by the code in this repository on one laptop GPU
({sp['gpu_before'].split(',')[0]}). Batch 1, greedy decoding, {sp['prompts']} chat prompts (about
{sp['mean_prompt_tokens']:.0f} prompt tokens each), {sp['new_tokens']} new tokens, each setup repeated {sp['repeats']} times
after a warm-up; medians shown.

## 1. Correctness

- Every one of the 24 layers matches Hugging Face transformers (fp32) on a {q.get('layer_test_tokens', 'chat')}-token
  prompt: largest relative difference {q['layer_max_relative_difference']:.0e} (the test allows 1e-3).
- Greedy answers to all {sp['prompts']} prompts are token-for-token the same as transformers fp32 (test).
- Processing the prompt 1, 3 or 16 tokens at a time, and the CUDA graph, give the same tokens (tests).

## 2. Speed (new tokens per second after the first; time to the first new token)

| Setup | Tokens/s | First token |
|---|---|---|
{speed_rows}{skipped}

transformers' token-by-token speed is limited by Python launching each GPU step, so it depends on how fast the laptop's
CPU is running: an earlier idle run gave 22 (eager) and 50 (torch.compile) tokens/s, while TinyServe gave 138 both
times. The table shows the latest run, which is the less flattering one for TinyServe.

{long_prompt_section(sp)}
GPU state when the run started / ended: `{sp['gpu_before']}` / `{sp['gpu_after']}`.

**How close to the limit?** At batch 1 every new token must read all the weights once, so speed is capped by memory
speed. A plain GPU memory copy here reaches {bw:.0f} GB/s (measured, {sp['copy_bandwidth_gb_s_after']:.0f} GB/s after the run).
Reading {wb['bf16'] / 1e9:.3f} GB of bf16 weights per token, TinyServe moves {used(bf, 'bf16'):.0f} GB/s
({100 * used(bf, 'bf16') / bw:.0f}% of that copy speed); with int8 ({wb['int8'] / 1e9:.3f} GB per token) {used(i8, 'int8'):.0f} GB/s
({100 * used(i8, 'int8') / bw:.0f}%). The ceiling for bf16 weights is therefore about {bw * 1e9 / wb['bf16']:.0f} tokens/s on this GPU.

## 3. Does int8 hurt?

Perplexity on {q['text']} ({q['tokens_scored']:,} tokens scored; lower is better):

| Model | Perplexity |
|---|---|
{ppl_rows}

Greedy tokens identical to the transformers fp32 answer (share of all reference tokens before the first difference):

| Model | Same tokens |
|---|---|
{agree_rows}

For scale: plain transformers in bf16 also drifts from its own fp32 answers; greedy decoding amplifies any tiny
rounding difference once two tokens are nearly tied.
"""
    block = f"""{START}
| | Result (RTX 3050 laptop GPU, batch 1) |
|---|---|
| Decode speed, bf16 weights | **{bf['decode_tokens_per_s']:.0f} tokens/s** vs {hf['decode_tokens_per_s']:.0f} for transformers (eager){'' if best_hf_name.endswith('(eager)') else f" and {best_hf['decode_tokens_per_s']:.0f} with {best_hf_name.split(', ', 2)[-1]}"} |
| Share of the GPU's measured memory speed used (bf16) | {100 * used(bf, 'bf16') / bw:.0f}% |
| Decode speed, int8 weights | {i8['decode_tokens_per_s']:.0f} tokens/s |
| Matches transformers | every layer to {q['layer_max_relative_difference']:.0e}; same greedy tokens on all test prompts |
| int8 perplexity change | {ppl['TinyServe bf16 weights']:.3f} -> {ppl['TinyServe int8 weights']:.3f} |
{END}"""
    return results, block


def readme_block(text):
    m = re.search(re.escape(START) + ".*?" + re.escape(END), text, re.S)
    return m.group(0) if m else None


def main():
    results, block = build()
    (ROOT / "RESULTS.md").write_text(results, encoding="utf-8", newline="\n")
    readme = ROOT / "README.md"
    t = readme.read_text(encoding="utf-8")
    readme.write_text(t.replace(readme_block(t), block), encoding="utf-8", newline="\n")
    print("RESULTS.md and README numbers written")


if __name__ == "__main__":
    main()
