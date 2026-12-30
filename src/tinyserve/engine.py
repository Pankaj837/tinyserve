"""Python side of TinyServe: loads build/libtinyserve.so with ctypes. The tokenizer stays in Python."""
import ctypes
import threading
from pathlib import Path

import numpy as np

from src.tinyserve.export import OUT, ROOT

LIB = ROOT / "build" / "libtinyserve.so"
D, L, V = 896, 24, 151936
PROMPT_KERNELS = ("matvec", "tiled", "tensor", "tensor-bf16")  # order matches ts_set_prompt_kernel
EOS = (151645, 151643)             # <|im_end|>, <|endoftext|>


class Engine:
    """One engine holds one conversation (one KV cache), so calls from several threads take turns."""

    def __init__(self, weights: Path = OUT, max_seq: int = 2048, int8: bool = False, lib: Path = LIB):
        self.lock = threading.RLock()
        self.lib = ctypes.CDLL(str(lib))
        self.lib.ts_load.restype = ctypes.c_void_p
        self.lib.ts_load.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
        self.lib.ts_error.restype = ctypes.c_char_p
        self.lib.ts_forward.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
        self.lib.ts_generate.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int,
                                         ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int),
                                         ctypes.POINTER(ctypes.c_float)]
        self.lib.ts_free.argtypes = [ctypes.c_void_p]
        self.h = self.lib.ts_load(str(weights).encode(), max_seq, int(int8))
        if not self.h:
            raise RuntimeError(self.lib.ts_error().decode())
        self.max_seq = max_seq

    def _handle(self):
        if not self.h:
            raise RuntimeError("engine is closed")
        return self.h

    def _check(self, rc):
        if rc < 0:
            raise RuntimeError(self.lib.ts_error().decode())
        return rc

    def forward(self, token: int, pos: int, layers: bool = False):
        """Logits (V,) for `token` at `pos` (the cache must already hold positions < pos); optionally the residual
        stream after every layer (L, D)."""
        logits = np.empty(V, np.float32)
        lay = np.empty((L, D), np.float32) if layers else None
        with self.lock:
            self._check(self.lib.ts_forward(self._handle(), token, pos, logits.ctypes.data,
                                            lay.ctypes.data if layers else None))
        return (logits, lay) if layers else logits

    def generate(self, prompt_ids, max_new: int = 64, eos=EOS, graph: bool = True):
        """Greedy decoding. Returns (new token ids, prompt ms, decode ms)."""
        self._handle()
        if max_new < 0:
            raise ValueError("max_new must be 0 or more")
        if len(prompt_ids) + max_new > self.max_seq:  # before the output array is allocated or ctypes wraps max_new
            raise RuntimeError("prompt + new tokens exceed the cache")
        if any(not 0 <= int(i) < V for i in prompt_ids):  # ctypes would silently wrap ids beyond 32 bits
            raise ValueError("token id outside the vocabulary")
        p = (ctypes.c_int * len(prompt_ids))(*prompt_ids)
        out = (ctypes.c_int * max(max_new, 1))()
        t = (ctypes.c_float * 2)()
        with self.lock:
            n = self._check(self.lib.ts_generate(self._handle(), p, len(prompt_ids), max_new, eos[0], eos[1],
                                                 int(graph), out, t))
        return list(out[:n]), t[0], t[1]

    def set_chunk(self, n: int):
        """Prompt tokens per pass (1..128)."""
        with self.lock:
            self._check(self.lib.ts_set_chunk(ctypes.c_void_p(self._handle()), n))

    def set_prompt_kernel(self, name: str):
        """Kernel for the prompt: "tensor" (default), "tensor-bf16", "tiled" or "matvec"."""
        if name not in PROMPT_KERNELS:
            raise ValueError(f"prompt kernel must be one of {PROMPT_KERNELS}")
        with self.lock:
            self._check(self.lib.ts_set_prompt_kernel(ctypes.c_void_p(self._handle()), PROMPT_KERNELS.index(name)))

    def set_split_decode(self, on: bool):
        """New-token attention split over the cache (default) or one block per head (for comparison)."""
        with self.lock:
            self._check(self.lib.ts_set_split_decode(ctypes.c_void_p(self._handle()), int(on)))

    def close(self):
        if getattr(self, "h", None):
            with self.lock:
                h, self.h = self.h, None
                if h:
                    self.lib.ts_free(h)

    def __del__(self):
        self.close()
