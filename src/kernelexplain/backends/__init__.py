"""Array backend dispatch (CPU BLAS + Numba, and optional CuPy CUDA GPU)."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any, Literal

import numpy as np

BackendName = Literal["auto", "cpu", "cupy"]
ResolvedBackend = Literal["cpu", "cupy"]

if "CUPY_CACHE_DIR" not in os.environ:
    _default_cupy_dir = Path.home() / ".cupy"
    if not (_default_cupy_dir.exists() and os.access(_default_cupy_dir, os.W_OK)) and not os.access(
        Path.home(), os.W_OK
    ):
        os.environ["CUPY_CACHE_DIR"] = str(Path(tempfile.gettempdir()) / "cupy_cache")

try:
    import cupy as cp

    _HAS_CUPY = True
except Exception:  # noqa: BLE001  # pragma: no cover
    cp = None
    _HAS_CUPY = False


def cupy_available() -> bool:
    """Return True if CuPy is installed and a CUDA GPU is accessible."""
    if not _HAS_CUPY:
        return False
    try:
        return int(cp.cuda.runtime.getDeviceCount()) > 0
    except Exception:  # noqa: BLE001
        return False


def resolve_backend(backend: BackendName, work_size: int = 0) -> ResolvedBackend:
    """Resolve ``"auto" | "cpu" | "cupy"`` to a concrete backend."""
    if backend == "cpu":
        return "cpu"
    if backend == "cupy":
        if not cupy_available():
            raise RuntimeError(
                "backend='cupy' requested, but CuPy / CUDA GPU is unavailable. "
                "Install with `pip install kernelexplain[gpu]` on a CUDA-capable machine."
            )
        return "cupy"
    if backend == "auto":
        if cupy_available() and work_size >= 1_000_000:
            return "cupy"
        return "cpu"
    raise ValueError(f"Unknown backend: {backend!r}. Expected 'auto', 'cpu', or 'cupy'.")


def get_xp(resolved: ResolvedBackend) -> Any:
    """Return the array module (``numpy`` or ``cupy``) for the resolved backend."""
    return cp if resolved == "cupy" else np


def to_host(arr: Any) -> np.ndarray:
    """Convert a NumPy or CuPy array to a host ``np.ndarray``."""
    if _HAS_CUPY and isinstance(arr, cp.ndarray):
        return cp.asnumpy(arr)
    return np.asarray(arr)
