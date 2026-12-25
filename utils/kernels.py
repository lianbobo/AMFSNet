"""Peak-one Gaussian RBF and its free-space Yukawa potential.

The physical source is a*exp(-d² r²). During fitting, scale each column by
d³/pi^(3/2) and use the length 1/(sqrt(2)*d) as its coordinate. This keeps
the previous LM conditioning, amplitude transport and iteration schedule.
"""
import os

os.environ.setdefault("CUPY_CACHE_IN_MEMORY", "1")
import numpy as np
import torch
import cupy as cp

from functools import lru_cache

from pathlib import Path

CUDA = Path(__file__).resolve().parents[1] / "cu"
DEVICE = (CUDA / "gaussian.cuh").read_text(encoding="utf8")
MATRIX = DEVICE + (CUDA / "gaussian.cu").read_text(encoding="utf8")


@lru_cache(None)
def kernel(text, name):
    return cp.RawKernel(text, name)


def rbf_parameters(sigma, coefficients):
    """Exact column change from the LM coordinates to physical d and amplitude."""
    d = (1.0 / np.sqrt(2.0)) / sigma
    return d, coefficients * (d / np.sqrt(np.pi)).pow(3)


def values(x, z, shape, k, *, physical=False):
    """physical=True takes d, otherwise shape is the LM length coordinate."""
    n, m = len(x), len(z)
    a, b, d = [x.new_empty((n, m)) for _ in range(3)]
    if not m:
        return a, b, d
    assert x.is_cuda and x.dtype == z.dtype == shape.dtype == torch.float64 and n * m < 2**31
    x, z, shape = x.contiguous(), z.contiguous(), shape.contiguous()
    with cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
        kernel(MATRIX, "gaussian")(
            ((n * m + 255) // 256,),
            (256,),
            (
                cp.asarray(x),
                cp.asarray(z),
                cp.asarray(shape),
                np.float64(k),
                np.int32(n),
                np.int32(m),
                np.int32(physical),
                cp.asarray(a),
                cp.asarray(b),
                cp.asarray(d),
            ),
        )
    return a, b, d


def features(x, z, shape, k, n=None, *, physical=False):
    P, Q, D = values(x, z, shape, k, physical=physical)
    if n is None:
        return P, None, Q
    dn = (x * n).sum(1, keepdim=True) - n @ z.T
    return P, D * dn, Q
