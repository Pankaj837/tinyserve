"""The engine against Hugging Face transformers (reference files from src/tinyserve/reference.py).

Needs an NVIDIA GPU, the built library and the exported weights; skipped otherwise (for example on GitHub's runners).
"""
import json

import numpy as np
import pytest

from src.tinyserve.engine import LIB, Engine
from src.tinyserve.export import OUT, ROOT

REF = ROOT / "models"
pytestmark = pytest.mark.skipif(not (LIB.exists() and OUT.exists() and (REF / "ref_greedy.json").exists()),
                                reason="needs the built engine, exported weights and reference files")


@pytest.fixture(scope="module")
def engine():
    e = Engine(OUT, max_seq=512)
    yield e
    e.close()


@pytest.fixture(scope="module")
def greedy():
    return json.loads((REF / "ref_greedy.json").read_text(encoding="utf-8"))


def test_every_layer_matches_reference(engine):
    r = np.load(REF / "ref_layers.npz")
    for p, tok in enumerate(r["ids"]):
        logits, layers = engine.forward(int(tok), p, layers=True)
        ref = r["layers"][:, p]
        rel = np.abs(layers - ref).max(1) / np.abs(ref).max(1)
        assert rel.max() < 1e-3, (p, rel.max())
        assert np.abs(logits - r["logits"][p]).max() < 1e-2
        assert logits.argmax() == r["logits"][p].argmax()


def test_greedy_tokens_match_fp32_reference(engine, greedy):
    for x in greedy["fp32"]:
        out, _, _ = engine.generate(x["prompt_ids"], len(x["new_ids"]))
        assert out == x["new_ids"], x["prompt"]


@pytest.mark.parametrize("chunk", [1, 3, 16, 128])
@pytest.mark.parametrize("kernel", ["tensor", "tiled", "matvec"])
def test_prompt_in_groups_gives_same_tokens(engine, greedy, chunk, kernel):
    engine.set_chunk(chunk)
    engine.set_prompt_kernel(kernel)
    try:
        for x in greedy["fp32"][:3]:
            out, _, _ = engine.generate(x["prompt_ids"], 24)
            assert out == x["new_ids"][:24]
    finally:
        engine.set_chunk(128)
        engine.set_prompt_kernel("tensor")


def test_matrix_multiply_prompt_matches_matrix_vector_logits(engine, greedy):
    """The prompt's last-token logits from the tiled kernel and from one-token-at-a-time steps agree closely."""
    ids = greedy["fp32"][1]["prompt_ids"]
    a = None
    for p, t in enumerate(ids):
        a = engine.forward(t, p)
    engine.generate(ids, 1)                      # fills the cache again through the matrix-multiply path
    b = engine.forward(ids[-1], len(ids) - 1)
    assert np.abs(a - b).max() < 1e-2


def test_cuda_graph_gives_same_tokens(engine, greedy):
    for x in greedy["fp32"][:3]:
        a, _, _ = engine.generate(x["prompt_ids"], 32, graph=False)
        b, _, _ = engine.generate(x["prompt_ids"], 32, graph=True)
        assert a == b


def test_cache_limit_is_an_error_not_a_crash(engine):
    with pytest.raises(RuntimeError):
        engine.generate([1] * 500, 64)
    with pytest.raises(RuntimeError):
        engine.forward(1, 512)


def test_split_decode_attention_matches_one_block_per_head(engine, greedy):
    """New-token attention split over the cache gives the same logits as the plain kernel, past several 64-key chunks."""
    ids = (greedy["fp32"][0]["prompt_ids"] * 10)[:200]
    out = {}
    for on in (False, True):
        engine.set_split_decode(on)
        for p, t in enumerate(ids):
            logits = engine.forward(t, p)
        out[on] = logits
    engine.set_split_decode(True)
    assert np.abs(out[True] - out[False]).max() < 1e-3
