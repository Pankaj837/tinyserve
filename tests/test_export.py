"""The weight file format, on a tiny made-up model (no GPU needed)."""
import torch

from src.tinyserve.export import HEADER_BYTES, write


def test_header_and_data_round_trip(tmp_path):
    ts = {"a": torch.arange(6, dtype=torch.bfloat16).reshape(2, 3), "b": torch.ones(4, dtype=torch.bfloat16)}
    path = write(ts, tmp_path / "m.bin")
    raw = path.read_bytes()
    lines = raw[:HEADER_BYTES].rstrip(b"\0").decode().splitlines()
    assert lines[0] == "TINYSERVE 1 2"
    name, dtype, ndim, d0, d1, off, nbytes = lines[1].split()
    assert (name, dtype, ndim, d0, d1) == ("a", "bf16", "2", "2", "3")
    data = raw[HEADER_BYTES + int(off): HEADER_BYTES + int(off) + int(nbytes)]
    back = torch.frombuffer(bytearray(data), dtype=torch.bfloat16).reshape(2, 3)
    assert torch.equal(back, ts["a"])


def test_rejects_other_dtypes(tmp_path):
    import pytest
    with pytest.raises(ValueError):
        write({"a": torch.zeros(2)}, tmp_path / "m.bin")
