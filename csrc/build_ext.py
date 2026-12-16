"""JIT loader for FlowGS custom CUDA kernels (pre-blend, unified hybrid rasterizer, associative merge)."""
from __future__ import annotations

from pathlib import Path

_EXT_CACHE = None


def load_flowgs_ext():
    from torch.utils.cpp_extension import load
    global _EXT_CACHE
    if _EXT_CACHE is not None:
        return _EXT_CACHE
    csrc_path = Path(__file__).resolve().parent / "hybrid_compositor.cu"
    _EXT_CACHE = load(
        name="flowgs_hybrid_compositor_v4",
        sources=[str(csrc_path)],
        extra_cuda_cflags=["-O3", "--use_fast_math"],
        verbose=False,
    )
    return _EXT_CACHE
