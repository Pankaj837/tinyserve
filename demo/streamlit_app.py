"""The online TinyServe page. It has no GPU, so it REPLAYS real answers recorded on the laptop (src/tinyserve/record.py)
at the speeds measured in the full benchmark. The live app, where you can type anything, is src/tinyserve/app.py and
needs an NVIDIA GPU.

Run:  pip install -r demo/requirements.txt   then   streamlit run demo/streamlit_app.py --server.address 127.0.0.1
"""
import json
import time
from pathlib import Path

import streamlit as st

HERE = Path(__file__).resolve().parent
CODE = "https://github.com/Pankaj837/tinyserve"
OURS = {"bf16": "TinyServe, bf16 weights + CUDA graph", "int8": "TinyServe, int8 weights + CUDA graph"}
THEIRS = {"default settings": "transformers, bf16 (eager)",
          "torch.compile (faster)": "transformers, bf16, static cache + torch.compile (default)"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def speeds(reports=HERE.parent / "reports"):
    """Setup -> (tokens per second, ms to the first token). transformers varies a lot between runs, so it gets its best one."""
    table, history = read(reports / "speed.json")["setups"], read(reports / "speed_history.json")
    out = {}
    for name, row in table.items():
        best = max([h["decode_tokens_per_s"].get(name, 0) for h in history] + [row["decode_tokens_per_s"]])
        out[name] = (best if name.startswith("transformers") else row["decode_tokens_per_s"], row["time_to_first_token_ms"])
    return out


def seconds(tokens, speed):
    """Time for the whole answer: the first token, then the others at the measured speed."""
    return speed[1] / 1000 + (tokens - 1) / speed[0]


def shown(tokens, speed, t):
    """How many tokens are out `t` seconds after the start."""
    return 0 if t < speed[1] / 1000 else min(tokens, 1 + int((t - speed[1] / 1000) * speed[0]))


def replay(sides, play):
    """sides: (title, pieces, speed). Side by side; with `play`, token by token."""
    slots = []
    for column, (title, _, _) in zip(st.columns(len(sides)), sides):
        with column:
            st.subheader(title)
            a, b = st.columns(2)
            slots.append((a.empty(), b.empty(), st.empty()))
    start, last = time.perf_counter(), max(seconds(len(p), s) for _, p, s in sides)
    while True:
        t = time.perf_counter() - start if play else last
        for (a, b, text), (_, p, s) in zip(slots, sides):
            k = shown(len(p), s, t) if t < last else len(p)
            a.metric("Speed", f"{s[0]:.0f} tokens/s")
            b.metric(f"Time for {len(p)} tokens", f"{min(t, seconds(len(p), s)):.2f} s")
            text.markdown("".join(p[:k]) or "...")
        if t >= last:
            return
        time.sleep(0.06)


def main():
    st.set_page_config(page_title="TinyServe", layout="wide")
    rec, speed = read(HERE / "recordings.json"), speeds()
    st.title("TinyServe")
    st.caption("A small language model running on a GPU engine I wrote from scratch in C++/CUDA, next to Hugging Face transformers.")
    st.info(f"**These answers are recorded, not made live.** TinyServe needs an NVIDIA GPU and this free website has none. The page plays "
            f"real answers from my laptop ({rec['gpu']}) at the speeds I measured there. "
            "I can show it live, with any question, on a call.")
    questions = {q["prompt"]: q["answers"] for q in rec["prompts"]}
    prompt = st.selectbox("Question", list(questions), index=4)
    left, right = st.columns(2)
    ours = left.radio("TinyServe weights", list(OURS), horizontal=True,
                      help="int8: one byte per weight. Faster, but the answer is often worded differently.")
    theirs = right.radio("Hugging Face transformers with", list(THEIRS), horizontal=True)
    play = st.button("Play", type="primary")
    replay([(f"TinyServe ({ours})", questions[prompt][OURS[ours]], speed[OURS[ours]]),
            (f"transformers ({theirs.split(' (')[0]})", questions[prompt][THEIRS[theirs]], speed[THEIRS[theirs]])], play)
    st.caption(f"Same model ({rec['model']}) and laptop, one user at a time, at most {rec['most_new_tokens']} new tokens. Speeds come from the "
               "full benchmark; for transformers, whose speed varies between runs, the best run is used. Tokens are spread evenly over "
               f"the time. These are all {len(questions)} fixed test questions, not picked ones. The model is very small (0.5 billion "
               f"parameters), so answers can be wrong on both sides. [Code, all results and limits]({CODE})")


if __name__ == "__main__":
    main()
