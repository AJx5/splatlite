"""PyTorch wrapper around raster.c: an autograd function whose backward pass is the C code."""
import ctypes
import hashlib
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch

SRC = Path(__file__).with_name("raster.c")
THREADS = int(os.environ.get("SPLAT_THREADS", os.cpu_count() or 1))
_lib = None


def lib():
    global _lib
    if _lib is None:
        so = Path(tempfile.gettempdir()) / f"splatlite_{os.getuid()}_{hashlib.sha256(SRC.read_bytes()).hexdigest()[:12]}.so"
        if not so.exists():
            tmp = so.with_suffix(f".{os.getpid()}.tmp")
            subprocess.run([os.environ.get("CC", "cc"), "-O3", "-march=native", "-ffast-math", "-fopenmp", "-shared", "-fPIC", str(SRC), "-o", str(tmp), "-lm"], check=True)
            tmp.replace(so)
        _lib = ctypes.CDLL(str(so))
    return _lib


def _p(a):
    return None if a is None else a.ctypes.data_as(ctypes.c_void_p)


def _call(m, A, ext, col, al, W, H, bg, dout=None):
    f = [np.ascontiguousarray(x.detach().numpy(), np.float32) for x in (m, A, ext, col, al)]
    out, trans = np.empty((H, W, 3), np.float32), np.empty((H, W), np.float32)
    grads = [np.zeros_like(f[i]) for i in (0, 1, 3, 4)] if dout is not None else [None] * 4
    d = np.ascontiguousarray(dout.numpy(), np.float32) if dout is not None else None
    lib().splat(len(f[0]), *map(_p, f), W, H, _p(np.asarray(bg, np.float32)), _p(out), _p(trans), _p(d), *map(_p, grads), THREADS)
    return out, trans, grads


class Splat(torch.autograd.Function):
    @staticmethod
    def forward(ctx, m, A, ext, col, al, W, H, bg):
        ctx.save_for_backward(m, A, ext, col, al); ctx.k = (W, H, bg)
        return torch.from_numpy(_call(m, A, ext, col, al, W, H, bg)[0])

    @staticmethod
    def backward(ctx, dout):
        g = [torch.from_numpy(x) for x in _call(*ctx.saved_tensors, *ctx.k, dout)[2]]
        return g[0], g[1], None, g[2], g[3], None, None, None
