"""Records real answers for the online demo, which has no GPU: each answer cut into the pieces its tokens add.

The prompts are the 8 fixed ones of reference.py, all of them, so no good-looking example was picked. Only the text is
kept; the page plays it at the speeds of the full benchmark (reports/speed.json and speed_history.json), because a single
short run says little about transformers, whose speed follows whatever else the CPU is doing. Writes demo/recordings.json.

Run:  python -m src.tinyserve.record
"""
import json
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.tinyserve.engine import Engine
from src.tinyserve.export import MODEL, OUT, REVISION, ROOT
from src.tinyserve.reference import PROMPTS, chat

NEW = 200
FILE = ROOT / "demo" / "recordings.json"


def pieces(tok, ids):
    """The text each token adds. A letter spread over several tokens appears with the last of them."""
    out, shown = [], ""
    for n in range(1, len(ids) + 1):
        text = tok.decode(ids[:n], skip_special_tokens=True)
        if text.endswith("\ufffd") and n < len(ids):
            out.append("")
            continue
        out.append(text[len(shown):])
        shown = text
    return out


def answers_engine(ids, int8):
    e = Engine(OUT, max_seq=1024, int8=int8)
    out = [e.generate(p, NEW)[0] for p in ids]
    e.close()
    return out


@torch.no_grad()
def answers_hf(ids, compiled):
    m = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=torch.bfloat16).cuda().eval()
    if compiled:
        m.generation_config.cache_implementation = "static"
        m.forward = torch.compile(m.forward, mode="default", fullgraph=True)
    kw = dict(max_new_tokens=NEW, do_sample=False, top_p=None, top_k=None, temperature=None, repetition_penalty=1.0)
    return [m.generate(torch.tensor([p], device="cuda"), **kw)[0, len(p):].tolist() for p in ids]


def main():
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    ids = [tok(chat(tok, p)).input_ids for p in PROMPTS]
    # the keys are the setup names of reports/speed.json
    sides = {"TinyServe, bf16 weights + CUDA graph": answers_engine(ids, False),
             "TinyServe, int8 weights + CUDA graph": answers_engine(ids, True),
             "transformers, bf16 (eager)": answers_hf(ids, False),
             "transformers, bf16, static cache + torch.compile (default)": answers_hf(ids, True)}
    res = {"gpu": torch.cuda.get_device_name(0), "date": time.strftime("%Y-%m-%d"), "model": MODEL, "most_new_tokens": NEW,
           "prompts": [{"prompt": p, "answers": {k: pieces(tok, v[i]) for k, v in sides.items()}} for i, p in enumerate(PROMPTS)]}
    FILE.parent.mkdir(exist_ok=True)
    FILE.write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    for q in res["prompts"]:
        print(q["prompt"][:40], [len(a) for a in q["answers"].values()], "same text as TinyServe bf16:",
              [a == q["answers"]["TinyServe, bf16 weights + CUDA graph"] for a in q["answers"].values()])


if __name__ == "__main__":
    main()
