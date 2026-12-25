"""Converts the Hugging Face checkpoint into one flat file the C++ engine reads.

File layout: first line "TINYSERVE 1 <n_tensors>", then one line per tensor "name dtype n_dims d0 d1 ... offset nbytes"
(offset counted from the end of the header, which is padded to 16384 bytes), then the raw little-endian data.
q/k/v projections are fused into one matrix (and bias) and gate/up into one matrix, so each needs one kernel call.

Run:  python -m src.tinyserve.export          (writes models/qwen2.5-0.5b.bf16.bin, about 0.99 GB)
"""
import json
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[2]
MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
OUT = ROOT / "models" / "qwen2.5-0.5b.bf16.bin"
HEADER_BYTES = 4096 * 4


def checkpoint() -> Path:
    return Path(snapshot_download(MODEL, revision=REVISION, allow_patterns=["*.json", "*.safetensors", "*.txt"]))


def tensors(ckpt: Path) -> dict:
    w = load_file(str(ckpt / "model.safetensors"))
    cfg = json.loads((ckpt / "config.json").read_text())
    out = {"embed": w["model.embed_tokens.weight"], "final_norm": w["model.norm.weight"]}
    for i in range(cfg["num_hidden_layers"]):
        p = f"model.layers.{i}."
        out[f"l{i}.attn_norm"] = w[p + "input_layernorm.weight"]
        out[f"l{i}.qkv"] = torch.cat([w[p + f"self_attn.{x}_proj.weight"] for x in "qkv"])
        out[f"l{i}.qkv_bias"] = torch.cat([w[p + f"self_attn.{x}_proj.bias"] for x in "qkv"])
        out[f"l{i}.o"] = w[p + "self_attn.o_proj.weight"]
        out[f"l{i}.mlp_norm"] = w[p + "post_attention_layernorm.weight"]
        out[f"l{i}.gate_up"] = torch.cat([w[p + "mlp.gate_proj.weight"], w[p + "mlp.up_proj.weight"]])
        out[f"l{i}.down"] = w[p + "mlp.down_proj.weight"]
    if "lm_head.weight" in w and not torch.equal(w["lm_head.weight"], w["model.embed_tokens.weight"]):
        raise ValueError("expected tied embeddings")
    return out


def write(ts: dict, path: Path):
    lines, blobs, offset = [], [], 0
    for name, t in ts.items():
        if t.dtype != torch.bfloat16:
            raise ValueError(f"{name}: expected bf16, got {t.dtype}")
        raw = t.contiguous().view(torch.int16).numpy().tobytes()
        lines.append(f"{name} bf16 {t.dim()} {' '.join(map(str, t.shape))} {offset} {len(raw)}")
        blobs.append(raw)
        offset += len(raw)
    header = (f"TINYSERVE 1 {len(ts)}\n" + "\n".join(lines) + "\n").encode()
    if len(header) > HEADER_BYTES:
        raise ValueError("header too long")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(header + b"\0" * (HEADER_BYTES - len(header)))
        for b in blobs:
            f.write(b)
    return path


def main():
    path = write(tensors(checkpoint()), OUT)
    print(path, f"{path.stat().st_size / 1e9:.3f} GB")


if __name__ == "__main__":
    np.seterr(all="raise")
    main()
