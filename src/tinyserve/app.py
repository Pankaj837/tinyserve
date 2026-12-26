"""Demo: chat with Qwen2.5-0.5B through TinyServe and see how fast it is.

Run:  streamlit run src/tinyserve/app.py
"""
import sys
import time
from pathlib import Path

import streamlit as st
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))    # Streamlit puts only this file's folder on the path
from src.tinyserve.engine import Engine  # noqa: E402
from src.tinyserve.export import MODEL, OUT, REVISION  # noqa: E402
from src.tinyserve.reference import chat  # noqa: E402

MAX_SEQ = 1024

st.set_page_config(page_title="TinyServe", layout="wide")
st.title("TinyServe: Qwen2.5-0.5B on a hand-written CUDA engine")


@st.cache_resource
def tokenizer():
    return AutoTokenizer.from_pretrained(MODEL, revision=REVISION)


@st.cache_resource
def engine(int8: bool):
    return Engine(OUT, max_seq=MAX_SEQ, int8=int8)


@st.cache_resource
def hf_model():
    return AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=torch.bfloat16).cuda().eval()


tok = tokenizer()
weights = st.sidebar.radio("Weights", ["bf16", "int8"], help="int8: one byte per weight plus one scale per row")
new = st.sidebar.slider("New tokens (at most)", 16, 512, 200, 16)
compare = st.sidebar.checkbox("Also run Hugging Face transformers (bf16) for comparison")
prompt = st.text_area("Your message", "Explain in three sentences why a KV cache makes text generation faster.")

if st.button("Generate", type="primary"):
    slots = [c.empty() for c in st.columns(2 if compare else 1)]     # replaced whole, so no old answer stays on screen
    for slot in slots:
        slot.caption("Running...")
    ids = tok(chat(tok, prompt)).input_ids
    if len(ids) + new > MAX_SEQ:
        for slot in slots:
            slot.empty()
        st.error(f"Your message is {len(ids)} tokens. With {new} new tokens that is more than the {MAX_SEQ} this demo keeps: "
                 "shorten it or ask for fewer new tokens.")
        st.stop()
    out, prompt_ms, decode_ms = engine(weights == "int8").generate(ids, new)
    with slots[0].container():
        st.subheader(f"TinyServe ({weights})")
        st.write(tok.decode(out, skip_special_tokens=True))
        a, b = st.columns(2)
        a.metric("Decode speed", f"{(len(out) - 1) / (decode_ms / 1000):.0f} tokens/s" if len(out) > 1 else "-")
        b.metric("Speed incl. prompt", f"{len(out) / ((prompt_ms + decode_ms) / 1000):.0f} tokens/s",
                 help="Same measure as shown for transformers, for a fair side-by-side comparison")
        st.caption(f"{len(ids)} prompt tokens in {prompt_ms:.0f} ms; {len(out)} new tokens. One run, neither side warmed up. "
                   "TinyServe runs first, so it also pays the time an idle laptop GPU needs to raise its clock (up to ~0.2 s).")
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
        with slots[1].container():
            st.subheader("transformers (bf16)")
            st.write(tok.decode(hf_out, skip_special_tokens=True))
            st.metric("Speed incl. prompt", f"{len(hf_out) / secs:.0f} tokens/s")
            st.caption("Includes the prompt time; compare with TinyServe's 'Speed incl. prompt'.")
