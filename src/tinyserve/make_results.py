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


def long_prompt_section(sp: dict, hist: list) -> str:
    """Prompt-processing comparison, written from the measured numbers only."""
    lp = sp.get("long_prompt_first_token_ms")
    if not lp:
        return ""
    n = sp["long_prompt_tokens"]
    best = lp["TinyServe, tensor cores (split activations)"]
    old = lp["TinyServe, grouped matrix-vector"]
    hf = min(r["long_prompt_first_token_ms"][EAGER] for r in hist if r["long_prompt_first_token_ms"])  # its best run
    rows = "\n".join(f"| {k} | {v:.0f} ms" + (f" (this run; its best run {hf:.0f} ms)" if k == EAGER else "") + " |"
                     for k, v in lp.items())
    verdict = (f"{hf / best:.1f}x faster than transformers' best run" if best < hf
               else f"transformers' best run is still {best / hf:.1f}x faster")
    return f"""**Prompt processing ({n}-token prompt, time to the first new token):**

| Setup | First token |
|---|---|
{rows}

The default prompt path multiplies on the tensor cores. Activations are fp32, so each is split into two bf16 numbers
(high and low part) and both are multiplied, which keeps close to fp32 accuracy (same greedy tokens as fp32 in the
tests) for twice the tensor-core work; "bf16 activations" drops the low part. Attention for the prompt reads each cached
key once per 8 tokens and 7 heads, with a running softmax. Together: {old / best:.1f}x faster than the matrix-vector
path; {verdict} ({best:.0f} vs {hf:.0f} ms). Further speed would need hand-written `mma` instructions and deeper
pipelining.
"""


EAGER = "transformers, bf16 (eager)"                    # its name in the reports
EAGER_SHOWN = "transformers, bf16 (default settings)"   # "eager" would suggest the slow attention mode; it runs SDPA


def history_section(hist: list) -> str:
    """Every benchmark run, because transformers' speed changes a lot from run to run."""
    names = [k for k in hist[0]["decode_tokens_per_s"] if all(k in r["decode_tokens_per_s"] for r in hist)]
    head = "| Run | " + " | ".join(names) + " |\n|---|" + "---|" * len(names)
    rows = "\n".join(f"| {i + 1} ({r['date']}) | " + " | ".join(
        f"{r['decode_tokens_per_s'][k]:.0f}" if k in r["decode_tokens_per_s"] else "-" for k in names) + " |"
        for i, r in enumerate(hist))
    return f"""**Every run (decode tokens/s):**

{head}
{rows}

transformers launches each GPU step from Python, so its speed probably follows the laptop CPU's clock (not recorded);
TinyServe replays one CUDA graph per token and barely moves. The engine's own code also changed a little between runs.
The headline numbers compare TinyServe with the
**best** transformers run, not the latest.

The two first-token columns are not timed the same way: TinyServe's is GPU time between two CUDA events inside the
engine, while transformers' is the wall-clock time of a whole one-token `generate` call, Python set-up included. So
the first-token gap favours TinyServe somewhat; the tokens/s columns are measured alike.
"""


def long_context_section(sp: dict) -> str:
    lc = sp.get("long_context_decode_tokens_per_s")
    if not lc:
        return ""
    a, b = lc["split over the cache"], lc["one block per head"]
    return f"""**Long chats (decode speed after a 1536-token prompt):** {a:.0f} tokens/s with the new-token attention split over
the cache in chunks of 64 positions (many blocks, each key read once for the 7 heads that share it), vs {b:.0f} tokens/s
with one block per head.
"""


def fresh_section(f: dict) -> str:
    n, e = f["prompts"], f["engines"]
    rows = "\n".join(f"| {name} | {r['prompts_identical']} of {n} | {100 * r['share_of_tokens_before_first_difference']:.1f}% |" for name, r in e.items())
    gaps = [d["gap_between_two_best_scores"] for r in e.values() for d in r["differences"]]
    p = f["perplexity_on_100_other_reviews"]
    return f"""### {n} prompts it had never seen

Written after the engine was final: questions, code, maths, eight other languages, emoji and odd spacing, chats with several turns,
and long prompts up to {f['longest_prompt_tokens']:,} tokens. Up to 128 new tokens each, {f['tokens_compared']:,} in all, compared with transformers fp32:

| Setup | Answers identical | Tokens before the first difference |
|---|---|---|
{rows}

Every difference starts where the reference's two best next tokens are almost tied (score gap at most {max(gaps):.2f}), so a very
small numerical difference decides. That is why transformers in bf16 leaves its own fp32 answer, and why int8 answers are often worded differently even though
perplexity on 100 other reviews does not move ({p['TinyServe bf16 weights']:.3f} for bf16 weights, {p['TinyServe int8 weights']:.3f} for int8, {p['transformers fp32']:.3f} for transformers fp32).

"""


def build():
    fresh = load("fresh")
    sp, q = load("speed"), load("quality")
    st = sp["setups"]
    best_hf_name = max((k for k in st if k.startswith("transformers")), key=lambda k: st[k]["decode_tokens_per_s"])
    hist = load("speed_history")
    hf_best = max(r["decode_tokens_per_s"][EAGER] for r in hist)        # most favourable run for transformers
    hfc_best = max(r["decode_tokens_per_s"].get(best_hf_name, 0) for r in hist)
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
  prompt, fed one token at a time: largest difference {q['layer_max_relative_difference']:.0e} of the largest value in that layer's output
  (the test allows 1e-3).
- Greedy answers to all {sp['prompts']} prompts are token-for-token the same as transformers fp32, 64 new tokens each (test).
- Processing the prompt 1, 3, 16 or 128 tokens at a time (24 new tokens), and the CUDA graph on or off (32), give the same
  tokens on 3 prompts (tests).

{fresh_section(fresh)}## 2. Speed (new tokens per second after the first; time to the first new token)

| Setup | Tokens/s | First token |
|---|---|---|
{speed_rows}{skipped}

{history_section(hist)}
{long_prompt_section(sp, hist)}
{long_context_section(sp)}
GPU state when the run started / ended: `{sp['gpu_before']}` / `{sp['gpu_after']}`.

**How close to the limit?** At batch 1 every new token must read all the weights once, so speed is capped by memory
speed. A plain GPU memory copy here reaches {bw:.0f} GB/s (measured, {sp['copy_bandwidth_gb_s_after']:.0f} GB/s after the run).
Reading {wb['bf16'] / 1e9:.3f} GB of bf16 weights per token, TinyServe moves {used(bf, 'bf16'):.0f} GB/s
({100 * used(bf, 'bf16') / bw:.0f}% of that copy speed); with int8 ({wb['int8'] / 1e9:.3f} GB per token) {used(i8, 'int8'):.0f} GB/s
({100 * used(i8, 'int8') / bw:.0f}%). At copy speed, bf16 weights would allow about {bw * 1e9 / wb['bf16']:.0f} tokens/s.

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
| Decode speed, bf16 weights | **{bf['decode_tokens_per_s']:.0f} tokens/s** vs {hf_best:.0f} for transformers with default settings{'' if best_hf_name.endswith('(eager)') else f" and {hfc_best:.0f} with {best_hf_name.split(', ', 2)[-1]}"} (their best of {len(hist)} runs) |
| Share of the GPU's measured memory speed used (bf16) | {100 * used(bf, 'bf16') / bw:.0f}% |
| Decode speed, int8 weights | {i8['decode_tokens_per_s']:.0f} tokens/s; same answer on {fresh['engines']['TinyServe int8 weights']['prompts_identical']} of {fresh['prompts']} new prompts, often worded differently |
| Matches transformers fp32 (bf16 weights) | every layer to {q['layer_max_relative_difference']:.0e}; same greedy tokens on all {sp['prompts']} test prompts and on {fresh['engines']['TinyServe bf16 weights']['prompts_identical']} of {fresh['prompts']} new ones (up to {fresh['longest_prompt_tokens']:,} tokens long) |
| int8 perplexity on 100 reviews (lower is better) | {ppl['TinyServe bf16 weights']:.3f} -> {ppl['TinyServe int8 weights']:.3f} |
{END}"""
    return results.replace(EAGER, EAGER_SHOWN), block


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
