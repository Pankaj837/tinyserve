"""Speed at batch 1 on this GPU: TinyServe vs Hugging Face transformers, same prompts, greedy, 128 new tokens.

Every setup runs the prompts REPEATS times (after a warm-up); we report the median decode speed (new tokens per
second, prompt excluded) and the median time to the first new token. Writes reports/speed.json.

Run:  python -m src.tinyserve.bench
"""
import json
import shutil
import statistics
import subprocess  # nosec B404
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.tinyserve.engine import Engine
from src.tinyserve.export import MODEL, OUT, REVISION, ROOT
from src.tinyserve.reference import PROMPTS, chat

NEW, REPEATS = 128, 5


def gpu_busy() -> str:  # runs only nvidia-smi, found on PATH, with fixed arguments
    """Other programs on the GPU make every number slower; record what was running."""
    smi = shutil.which("nvidia-smi")
    if not smi:
        return "unknown"
    r = subprocess.run([smi, "--query-gpu=name,utilization.gpu,memory.used", "--format=csv,noheader"],  # nosec B603
                       capture_output=True, text=True, timeout=20, check=False)
    return r.stdout.strip()


def copy_bandwidth_gb_s(mb: int = 512, repeats: int = 20) -> float:
    """The GPU's practical memory speed: a device-to-device copy reads and writes every byte once."""
    a = torch.empty(mb * 2**20, dtype=torch.uint8, device="cuda")
    b = torch.empty_like(a)
    times = []
    for _ in range(repeats):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        b.copy_(a)
        e1.record()
        torch.cuda.synchronize()
        times.append(e0.elapsed_time(e1) / 1000)
    del a, b
    torch.cuda.empty_cache()
    return 2 * mb * 2**20 / statistics.median(times) / 1e9


def weight_bytes_per_token(int8: bool) -> int:
    """Bytes of weights one decode step reads: every matrix once (the output layer is the 151936 x 896 embedding),
    plus the norms and biases, and for int8 one 4-byte scale per row."""
    d, ff, v, layers, qkv = 896, 4864, 151936, 24, 1152
    rows_cols = [(qkv, d), (d, d), (2 * ff, d), (d, ff)]
    per = 1 if int8 else 2
    mats = layers * sum(r * c * per + (4 * r if int8 else 0) for r, c in rows_cols) + v * d * per + (4 * v if int8 else 0)
    small = (layers * (2 * d + qkv) + d) * 2 + d * 2   # norms, biases, one embedding row
    return mats + small


def run_engine(ids, int8, graph):
    e = Engine(OUT, max_seq=1024, int8=int8)
    e.generate(ids[0], 16, eos=(-1, -1), graph=graph)       # warm-up
    speed, first = [], []
    for _ in range(REPEATS):
        for p in ids:
            out, pm, dm = e.generate(p, NEW, eos=(-1, -1), graph=graph)
            speed.append((len(out) - 1) / (dm / 1000))     # tokens after the first, over decode time
            first.append(pm)
    e.close()
    return statistics.median(speed), statistics.median(first)


LONG = 512  # tokens in the long prompt


def long_prompt_ms(tok):
    """Time to the first new token for one 512-token prompt: TinyServe with each prompt kernel, and transformers."""
    text = " ".join(PROMPTS) * 20
    ids = tok(text).input_ids[:LONG]
    out = {}
    e = Engine(OUT, max_seq=1024)
    for name, kernel in (("TinyServe, tensor cores (split activations)", "tensor"),
                         ("TinyServe, tensor cores (bf16 activations)", "tensor-bf16"),
                         ("TinyServe, tiled fp32 matrix multiply", "tiled"),
                         ("TinyServe, grouped matrix-vector", "matvec")):
        e.set_prompt_kernel(kernel)
        e.generate(ids, 1)
        out[name] = round(statistics.median([e.generate(ids, 1)[1] for _ in range(REPEATS)]), 1)
    e.close()
    m = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=torch.bfloat16).cuda().eval()
    x = torch.tensor([ids], device="cuda")
    kw = dict(do_sample=False, top_p=None, top_k=None, temperature=None, max_new_tokens=1)
    m.generate(x, **kw)
    t = []
    for _ in range(REPEATS):
        torch.cuda.synchronize()
        a = time.perf_counter()
        m.generate(x, **kw)
        torch.cuda.synchronize()
        t.append((time.perf_counter() - a) * 1000)
    out["transformers, bf16 (eager)"] = round(statistics.median(t), 1)
    del m
    torch.cuda.empty_cache()
    return out


def long_context_decode(tok):
    """Decode speed after a 1536-token prompt, with the new-token attention split over the cache or not."""
    ids = tok(" ".join(PROMPTS) * 60).input_ids[:1536]
    e = Engine(OUT, max_seq=2048)
    out = {}
    for name, on in (("split over the cache", True), ("one block per head", False)):
        e.set_split_decode(on)
        e.generate(ids, 8, eos=(-1, -1))
        r = [e.generate(ids, NEW, eos=(-1, -1)) for _ in range(REPEATS)]
        out[name] = round(statistics.median([(len(o) - 1) / (d / 1000) for o, _, d in r]), 1)
    e.close()
    return out


@torch.no_grad()
def run_hf(ids, compiled):  # compiled: False, or a torch.compile mode
    m = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=torch.bfloat16).cuda().eval()
    kw = dict(do_sample=False, top_p=None, top_k=None, temperature=None, repetition_penalty=1.0,
              min_new_tokens=NEW, max_new_tokens=NEW)
    if compiled:
        m.generation_config.cache_implementation = "static"
        m.forward = torch.compile(m.forward, mode=compiled, fullgraph=True)
    t = [torch.tensor([p], device="cuda") for p in ids]
    for _ in range(2 if compiled else 1):                     # warm-up (compiling takes a while)
        m.generate(t[0], **kw)
    speed, first = [], []
    for _ in range(REPEATS):
        for x in t:
            torch.cuda.synchronize()
            a = time.perf_counter()
            m.generate(x, **{**kw, "min_new_tokens": 1, "max_new_tokens": 1})
            torch.cuda.synchronize()
            b = time.perf_counter()
            m.generate(x, **kw)
            torch.cuda.synchronize()
            c = time.perf_counter()
            first.append((b - a) * 1000)
            speed.append((NEW - 1) / ((c - b) - (b - a)))
    del m
    torch.cuda.empty_cache()
    return statistics.median(speed), statistics.median(first)


def main():
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    ids = [tok(chat(tok, p)).input_ids for p in PROMPTS]
    res = {"gpu_before": gpu_busy(), "new_tokens": NEW, "repeats": REPEATS, "prompts": len(ids),
           "mean_prompt_tokens": sum(map(len, ids)) / len(ids), "setups": {},
           "copy_bandwidth_gb_s": round(copy_bandwidth_gb_s(), 1),
           "weight_bytes_per_token": {"bf16": weight_bytes_per_token(False), "int8": weight_bytes_per_token(True)}}
    setups = [("transformers, bf16 (eager)", lambda: run_hf(ids, False)),
              ("TinyServe, bf16 weights", lambda: run_engine(ids, False, False)),
              ("TinyServe, bf16 weights + CUDA graph", lambda: run_engine(ids, False, True)),
              ("TinyServe, int8 weights + CUDA graph", lambda: run_engine(ids, True, True))]
    for name, fn in setups:
        s, f = fn()
        res["setups"][name] = {"decode_tokens_per_s": round(s, 1), "time_to_first_token_ms": round(f, 1)}
        print(f"{name:52s} {s:7.1f} tok/s   first token {f:7.1f} ms", flush=True)
    # torch.compile can crash the whole process on some machines, so each mode runs in a child process
    tried = []
    for mode in ("reduce-overhead", "default"):
        r = subprocess.run([sys.executable, "-m", "src.tinyserve.bench", "--compiled", mode],  # nosec B603
                           capture_output=True, text=True, timeout=3600, check=False)
        line = [x for x in r.stdout.splitlines() if x.startswith("RESULT ")]
        if r.returncode == 0 and line:
            s_, f_ = map(float, line[-1].split()[1:])
            name = f"transformers, bf16, static cache + torch.compile ({mode})"
            res["setups"][name] = {"decode_tokens_per_s": round(s_, 1), "time_to_first_token_ms": round(f_, 1)}
            print(f"{name:52s} {s_:7.1f} tok/s   first token {f_:7.1f} ms", flush=True)
            break
        tried.append(f"mode {mode}: exit code {r.returncode}" + (" (segmentation fault inside torch.compile)" if r.returncode == -11 else ""))
    if tried:
        res["compile_attempts_failed"] = tried
    res["long_prompt_tokens"] = LONG
    res["long_prompt_first_token_ms"] = long_prompt_ms(tok)
    for k, v in res["long_prompt_first_token_ms"].items():
        print(f"{LONG}-token prompt, {k:40s} first token {v:7.1f} ms", flush=True)
    res["long_context_decode_tokens_per_s"] = long_context_decode(tok)
    for k, v in res["long_context_decode_tokens_per_s"].items():
        print(f"decode after a 1536-token prompt, attention {k:24s} {v:7.1f} tok/s", flush=True)
    res["copy_bandwidth_gb_s_after"] = round(copy_bandwidth_gb_s(), 1)
    res["gpu_after"] = gpu_busy()
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "speed.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    # every run is kept: transformers' speed depends on the CPU's clock and varies a lot between runs
    hist_path = ROOT / "reports" / "speed_history.json"
    hist = json.loads(hist_path.read_text(encoding="utf-8")) if hist_path.exists() else []
    hist.append({"date": time.strftime("%Y-%m-%d"),
                 "decode_tokens_per_s": {k: v["decode_tokens_per_s"] for k, v in res["setups"].items()},
                 "long_prompt_first_token_ms": res["long_prompt_first_token_ms"]})
    hist_path.write_text(json.dumps(hist, indent=1) + "\n", encoding="utf-8")


def child(mode):
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    ids = [tok(chat(tok, p)).input_ids for p in PROMPTS]
    s_, f_ = run_hf(ids, mode)
    print("RESULT", s_, f_, flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--compiled":
        child(sys.argv[2])
    else:
        main()
