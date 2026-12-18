"""Reference outputs from Hugging Face transformers, used by the tests.

  models/ref_layers.npz   one prompt: token ids, the output of every decoder layer and the final logits (fp32 model)
  models/ref_greedy.json  greedy continuations of fixed prompts, from the fp32 model and from the bf16 model

Run:  python -m src.tinyserve.reference
"""
import json

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.tinyserve.export import MODEL, REVISION, ROOT

PROMPTS = [
    "The capital of France is",
    "Write a short poem about the sea.",
    "Explain what a KV cache is in one paragraph.",
    "List three prime numbers greater than 100:",
    "def fibonacci(n):",
    "Translate to German: The weather is nice today.",
    "What is 17 times 23?",
    "Summarise the plot of Romeo and Juliet in two sentences.",
]
NEW_TOKENS = 64


def chat(tok, text):
    return tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def main():
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    out = {}
    for name, dtype in (("fp32", torch.float32), ("bf16", torch.bfloat16)):
        m = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=dtype).cuda().eval()
        if name == "fp32":
            ids = tok(chat(tok, PROMPTS[0]), return_tensors="pt").input_ids.cuda()
            layers = []
            hooks = [lyr.register_forward_hook(lambda _m, _i, o, acc=layers: acc.append(o[0] if isinstance(o, tuple) else o))
                     for lyr in m.model.layers]
            logits = m(ids).logits
            for h in hooks:
                h.remove()
            np.savez_compressed(ROOT / "models" / "ref_layers.npz", ids=ids[0].cpu().numpy(),
                                layers=torch.stack([x[0] for x in layers]).float().cpu().numpy(),
                                logits=logits[0].float().cpu().numpy())
        gens = []
        for p in PROMPTS:
            ids = tok(chat(tok, p), return_tensors="pt").input_ids.cuda()
            g = m.generate(ids, max_new_tokens=NEW_TOKENS, do_sample=False, top_p=None, top_k=None, temperature=None,
                           repetition_penalty=1.0)   # the checkpoint default is 1.1; plain greedy here
            gens.append({"prompt": p, "prompt_ids": ids[0].tolist(), "new_ids": g[0, ids.shape[1]:].tolist()})
        out[name] = gens
        del m
        torch.cuda.empty_cache()
    agree = np.mean([np.mean(np.array(a["new_ids"][:min(len(a["new_ids"]), len(b["new_ids"]))]) ==
                             np.array(b["new_ids"][:min(len(a["new_ids"]), len(b["new_ids"]))]))
                     for a, b in zip(out["fp32"], out["bf16"])])
    out["fp32_vs_bf16_token_agreement"] = float(agree)
    (ROOT / "models" / "ref_greedy.json").write_text(json.dumps(out), encoding="utf-8")
    print("saved; transformers fp32 vs bf16 greedy agreement:", round(agree, 3))


if __name__ == "__main__":
    main()
