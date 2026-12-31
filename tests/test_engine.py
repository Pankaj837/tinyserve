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
    """The cache filled by the matrix-multiply prompt path gives the same last-token logits as one-token-at-a-time steps."""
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
    for huge in (2**31 - 1, 2**32 + 5):  # would overflow, or be cut to 5, as a 32-bit int
        with pytest.raises(RuntimeError, match="exceed the cache"):
            engine.generate([1], huge)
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


@pytest.mark.parametrize("bad", [[151936], [-1], [2**40], [5, 151936]])
def test_rejects_token_ids_outside_the_vocabulary(engine, bad):
    with pytest.raises(ValueError, match="vocabulary"):
        engine.generate(bad, 3)


def test_clear_errors_for_bad_arguments(engine):
    with pytest.raises(RuntimeError, match="empty"):
        engine.generate([], 3)
    with pytest.raises(ValueError, match="max_new"):
        engine.generate([5], -1)
    with pytest.raises(ValueError, match="prompt kernel"):
        engine.set_prompt_kernel("nope")
    with pytest.raises(RuntimeError, match="vocabulary"):
        engine.forward(151936, 0)
    assert engine.generate([5], 0)[0] == []


def test_int8_mostly_picks_the_same_next_token():
    """int8 changes the numbers a little, so this asks for the same top token at 30 of the 34 positions (32 when written)."""
    r = np.load(REF / "ref_layers.npz")
    e = Engine(OUT, max_seq=64, int8=True)
    try:
        same = sum(e.forward(int(t), p).argmax() == r["logits"][p].argmax() for p, t in enumerate(r["ids"]))
    finally:
        e.close()
    assert same >= 30, same


def test_use_after_close_raises_instead_of_crashing():
    e = Engine(OUT, max_seq=64)
    e.close()
    e.close()  # closing twice is fine
    with pytest.raises(RuntimeError, match="closed"):
        e.generate([5], 3)
    with pytest.raises(RuntimeError, match="closed"):
        e.forward(5, 0)


def test_failed_load_gives_its_memory_back():
    import torch
    free0 = torch.cuda.mem_get_info()[0]
    for _ in range(3):
        with pytest.raises(RuntimeError, match="out of memory"):
            Engine(OUT, max_seq=10**7)  # the KV cache alone would need ~350 GB
    assert free0 - torch.cuda.mem_get_info()[0] < 64 * 2**20
    with pytest.raises(RuntimeError, match="max_seq"):
        Engine(OUT, max_seq=0)
