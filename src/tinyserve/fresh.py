"""A second exam on prompts the engine had never seen: 40 prompts in many styles, 128 new tokens each, compared token by
token with the fp32 model in transformers. The first test used 8 short English prompts and 64 tokens.

The set was written before any of it was run: questions, code, maths, eight languages and scripts, emoji, odd spacing,
chats with several turns or a system message, and long prompts (up to about 1,900 tokens) made from public reviews.
Two correct programs can still part ways when the model's two best next tokens are almost tied, because rounding then
decides. So for every difference the gap between those two scores is reported: a tiny gap means a tie, a large one a bug.

Writes reports/fresh.json.     Run:  python -m src.tinyserve.fresh
"""
import json

import numpy as np
import pandas as pd
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.tinyserve.engine import Engine
from src.tinyserve.export import MODEL, OUT, REVISION, ROOT
from src.tinyserve.quality import DATA_REVISION, DATASET, nll_engine, nll_hf

NEW_TOKENS = 128
SINGLE = {
    "english": ["How do vaccines work?", "Give me a packing list for three days of hiking.", "Why is the sky blue but sunsets red?",
                "Write a polite email asking for a deadline extension.", "What are the pros and cons of electric cars?",
                "Tell me a joke about a penguin.", "Explain inflation to a ten year old.", "Who wrote Pride and Prejudice, and when?"],
    "code": ["Write a Python function that checks if a string is a palindrome.", "SELECT name FROM users WHERE", "Fix this: for i in range(10) print(i)",
             "Write a C function that reverses an array in place.", "What does `git rebase` do?", '{"name": "Asha", "items": [1, 2,'],
    "maths": ["What is 144 divided by 12, plus 7?", "Solve for x: 3x + 5 = 20.", "Is 91 a prime number?", "Convert 72 degrees Fahrenheit to Celsius."],
    "languages": ["भारत की राजधानी क्या है?", "请用一句话介绍长城。", "¿Cuál es el río más largo de América del Sur?", "Quelle est la recette des crêpes ?",
                  "日本で一番高い山は何ですか？", "ما هي عاصمة مصر؟", "Какая самая большая планета?", "대한민국의 수도는 어디인가요?"],
    "odd input": ["🎉🎂🎁 what am I celebrating?", "hELLO    tHERE\n\n\n  how   aRe yOu", "a", "???", "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"],
}
CHATS = [
    [{"role": "system", "content": "You are a pirate. Answer in one sentence."}, {"role": "user", "content": "How do I boil an egg?"}],
    [{"role": "user", "content": "My name is Ravi and I like chess."}, {"role": "assistant", "content": "Nice to meet you, Ravi!"},
     {"role": "user", "content": "What is my name and hobby?"}],
    [{"role": "user", "content": "Pick a number between 1 and 10."}, {"role": "assistant", "content": "7"},
     {"role": "user", "content": "Double it."}, {"role": "assistant", "content": "14"}, {"role": "user", "content": "Now subtract 4."}],
    [{"role": "system", "content": "Reply only with JSON."}, {"role": "user", "content": "Give me two fruits and their colours."}],
]
LONG = (300, 600, 1000, 1400, 1900)          # prompt lengths in tokens, about
REVIEWS = slice(5000, 5100)                  # rows of the review test split used here (quality.py uses the first 100)


def prompts(tok, reviews):
    out = [(kind, [{"role": "user", "content": p}]) for kind, ps in SINGLE.items() for p in ps]
    out += [("chat with several turns", c) for c in CHATS]
    text = tok("\n\n".join(reviews)).input_ids
    out += [("long prompt", [{"role": "user", "content": "Summarise what these reviewers liked and disliked:\n\n" + tok.decode(text[i * 2000:i * 2000 + n])}])
            for i, n in enumerate(LONG)]
    return [(kind, tok(tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True)).input_ids) for kind, m in out]


@torch.no_grad()
def greedy(m, ids):
    g = m.generate(torch.tensor([ids], device="cuda"), max_new_tokens=NEW_TOKENS, do_sample=False, top_p=None, top_k=None, temperature=None,
                   repetition_penalty=1.0, return_dict_in_generate=True, output_logits=True)
    top = [torch.topk(x[0].float(), 2).values for x in g.logits]
    return g.sequences[0, len(ids):].tolist(), [float(t[0] - t[1]) for t in top]


def compare(ref, ref_gap, out):
    """(tokens equal before the first difference, gap between the reference's two best scores there or None)."""
    k = next((i for i, (a, b) in enumerate(zip(ref, out)) if a != b), min(len(ref), len(out)))
    return k, (None if out == ref else ref_gap[min(k, len(ref_gap) - 1)])


def main():
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    f = hf_hub_download(DATASET, "amazon_polarity/test-00000-of-00001.parquet", repo_type="dataset", revision=DATA_REVISION)
    df = pd.read_parquet(f).iloc[REVIEWS]
    reviews = [f"{t}. {c}" for t, c in zip(df["title"], df["content"])]
    sets = prompts(tok, reviews)
    texts = [tok(r).input_ids[:128] for r in reviews]
    runs = {}
    ppl = {}
    for name, dtype in (("fp32", torch.float32), ("transformers bf16", torch.bfloat16)):
        m = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=dtype).cuda().eval()
        runs[name] = [greedy(m, ids) for _, ids in sets]
        if name == "fp32":
            ppl["transformers fp32"] = float(np.exp(np.mean(sum((nll_hf(m, x) for x in texts), []))))
        del m
        torch.cuda.empty_cache()
    for name, int8 in (("TinyServe bf16 weights", False), ("TinyServe int8 weights", True)):
        e = Engine(OUT, max_seq=2304, int8=int8)
        runs[name] = [(e.generate(ids, NEW_TOKENS)[0], None) for _, ids in sets]
        ppl[name] = float(np.exp(np.mean(sum((nll_engine(e, x) for x in texts), []))))
        e.close()
    total = sum(len(r) for r, _ in runs["fp32"])
    res = {"prompts": len(sets), "longest_prompt_tokens": max(len(i) for _, i in sets), "tokens_compared": total, "engines": {},
           "perplexity_on_100_other_reviews": ppl}
    for name in runs:
        if name == "fp32":
            continue
        rows, same = [], 0
        for (kind, ids), (ref, gap), (out, _) in zip(sets, runs["fp32"], runs[name]):
            k, g = compare(ref, gap, out)
            same += k
            if g is not None:
                rows.append({"kind": kind, "prompt_tokens": len(ids), "same_tokens_before": k, "gap_between_two_best_scores": g})
        res["engines"][name] = {"prompts_identical": len(sets) - len(rows), "share_of_tokens_before_first_difference": same / total, "differences": rows}
        print(name, json.dumps(res["engines"][name]), flush=True)
    print(json.dumps({k: v for k, v in res.items() if k != "engines"}))
    (ROOT / "reports" / "fresh.json").write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
