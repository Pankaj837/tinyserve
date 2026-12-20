"""Demo: chat with Qwen2.5-0.5B through TinyServe and see how fast it is.

Run:  streamlit run src/tinyserve/app.py
"""
import time

import streamlit as st
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.tinyserve.engine import Engine
from src.tinyserve.export import MODEL, OUT, REVISION
from src.tinyserve.reference import chat

st.set_page_config(page_title="TinyServe", layout="wide")
st.title("TinyServe: Qwen2.5-0.5B on a hand-written CUDA engine")


@st.cache_resource
def tokenizer():
    return AutoTokenizer.from_pretrained(MODEL, revision=REVISION)


@st.cache_resource
def engine(int8: bool):
    return Engine(OUT, max_seq=1024, int8=int8)


@st.cache_resource
def hf_model():
    return AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=torch.bfloat16).cuda().eval()


tok = tokenizer()
weights = st.sidebar.radio("Weights", ["bf16", "int8"], help="int8: one byte per weight plus one scale per row")
new = st.sidebar.slider("New tokens (at most)", 16, 512, 200, 16)
compare = st.sidebar.checkbox("Also run Hugging Face transformers (bf16) for comparison")
prompt = st.text_area("Your message", "Explain in three sentences why a KV cache makes text generation faster.")

if st.button("Generate", type="primary"):
    ids = tok(chat(tok, prompt)).input_ids
    out, prompt_ms, decode_ms = engine(weights == "int8").generate(ids, new)
    cols = st.columns(2 if compare else 1)
    with cols[0]:
        st.subheader(f"TinyServe ({weights})")
        st.write(tok.decode(out, skip_special_tokens=True))
        a, b = st.columns(2)
        a.metric("Decode speed", f"{(len(out) - 1) / (decode_ms / 1000):.0f} tokens/s")
        b.metric("Speed incl. prompt", f"{len(out) / ((prompt_ms + decode_ms) / 1000):.0f} tokens/s",
                 help="Same measure as shown for transformers, for a fair side-by-side comparison")
        st.caption(f"{len(ids)} prompt tokens in {prompt_ms:.0f} ms; {len(out)} new tokens. One run, no warm-up: TinyServe "
                   "runs first, so it also pays the time an idle laptop GPU needs to raise its clock (up to ~0.2 s).")
    if compare:
        m = hf_model()
        with torch.no_grad():
            x = torch.tensor([ids], device="cuda")
            torch.cuda.synchronize()
            t = time.perf_counter()
            g = m.generate(x, max_new_tokens=new, do_sample=False, top_p=None, top_k=None, temperature=None,
                           repetition_penalty=1.0)
            torch.cuda.synchronize()
            secs = time.perf_counter() - t
        hf_out = g[0, len(ids):].tolist()
        with cols[1]:
            st.subheader("transformers (bf16)")
            st.write(tok.decode(hf_out, skip_special_tokens=True))
            st.metric("Speed incl. prompt", f"{len(hf_out) / secs:.0f} tokens/s")
            st.caption("Includes the prompt time; compare with TinyServe's 'Speed incl. prompt'.")
