"""Does int8 hurt? Perplexity on a fixed public text, plus greedy-token agreement with the fp32 reference.

Text: the first N_TEXTS reviews of the amazon_polarity test split (pinned revision, already cached), each cut to
MAX_TOKENS tokens. Perplexity = exp(mean negative log-likelihood of each next token). Lower is better.
Writes reports/quality.json.

Run:  python -m src.tinyserve.quality
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.tinyserve.engine import Engine
from src.tinyserve.export import MODEL, OUT, REVISION, ROOT

DATASET, DATA_REVISION = "fancyzhx/amazon_polarity", "9d9c45c18f8c3cf1b23a3c27917b60cbf28f3289"
N_TEXTS, MAX_TOKENS = 100, 128


def texts(tok):
    f = hf_hub_download(DATASET, "amazon_polarity/test-00000-of-00001.parquet", repo_type="dataset",
                        revision=DATA_REVISION)
    df = pd.read_parquet(f).head(N_TEXTS)
    return [tok(f"{t}. {c}").input_ids[:MAX_TOKENS] for t, c in zip(df["title"], df["content"])]


def nll_engine(e, ids):
    out = []
    for p, t in enumerate(ids[:-1]):
        lg = e.forward(t, p).astype(np.float64)
        m = lg.max()
        out.append(m + np.log(np.exp(lg - m).sum()) - lg[ids[p + 1]])
    return out


@torch.no_grad()
def nll_hf(m, ids):
    lg = m(torch.tensor([ids], device="cuda")).logits[0, :-1].double()
    return (torch.logsumexp(lg, -1) - lg.gather(1, torch.tensor(ids[1:], device="cuda")[:, None])[:, 0]).tolist()


def agreement(e, ref):
    """Share of the fp32 reference's greedy tokens reproduced before the first difference, over all prompts."""
    same = total = 0
    for x in ref:
        out, _, _ = e.generate(x["prompt_ids"], len(x["new_ids"]))
        k = 0
        while k < min(len(out), len(x["new_ids"])) and out[k] == x["new_ids"][k]:
            k += 1
        same, total = same + k, total + len(x["new_ids"])
    return same / total


def main():
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    data = texts(tok)
    res = {"text": f"{DATASET} test, first {N_TEXTS} reviews, up to {MAX_TOKENS} tokens each",
           "tokens_scored": sum(len(x) - 1 for x in data), "perplexity": {}, "greedy_tokens_same_as_fp32_reference": {}}
    m = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=torch.float32).cuda().eval()
    res["perplexity"]["transformers fp32"] = float(np.exp(np.mean(sum((nll_hf(m, x) for x in data), []))))
    del m
    torch.cuda.empty_cache()
    ref = json.loads(Path(ROOT / "models" / "ref_greedy.json").read_text(encoding="utf-8"))
    layers = np.load(ROOT / "models" / "ref_layers.npz")
    e = Engine(OUT, max_seq=512)
    worst = 0.0
    for p, t in enumerate(layers["ids"]):
        _, lay = e.forward(int(t), p, layers=True)
        ref_l = layers["layers"][:, p]
        worst = max(worst, float((np.abs(lay - ref_l).max(1) / np.abs(ref_l).max(1)).max()))
    e.close()
    res["layer_test_tokens"], res["layer_max_relative_difference"] = len(layers["ids"]), worst
    for name, int8 in (("TinyServe bf16 weights", False), ("TinyServe int8 weights", True)):
        e = Engine(OUT, max_seq=512, int8=int8)
        res["perplexity"][name] = float(np.exp(np.mean(sum((nll_engine(e, x) for x in data), []))))
        res["greedy_tokens_same_as_fp32_reference"][name] = round(agreement(e, ref["fp32"]), 3)
        e.close()
    res["greedy_tokens_same_as_fp32_reference"]["transformers bf16"] = round(
        sum(_prefix(a["new_ids"], b["new_ids"]) for a, b in zip(ref["bf16"], ref["fp32"]))
        / sum(len(b["new_ids"]) for b in ref["fp32"]), 3)
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "quality.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


def _prefix(a, b):
    k = 0
    while k < min(len(a), len(b)) and a[k] == b[k]:
        k += 1
    return k


if __name__ == "__main__":
    main()
