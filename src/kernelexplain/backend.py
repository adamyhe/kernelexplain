"""Array backend dispatch (NumPy/SciPy CPU, Numba parallel CPU, and CuPy CUDA GPU)."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any, Literal

import numpy as np
from scipy.special import erfcx as _scipy_erfcx

BackendName = Literal["auto", "numpy", "numba", "cupy"]
ResolvedBackend = Literal["numpy", "numba", "cupy"]

if "CUPY_CACHE_DIR" not in os.environ:
    _default_cupy_dir = Path.home() / ".cupy"
    if not (_default_cupy_dir.exists() and os.access(_default_cupy_dir, os.W_OK)) and not os.access(
        Path.home(), os.W_OK
    ):
        os.environ["CUPY_CACHE_DIR"] = str(Path(tempfile.gettempdir()) / "cupy_cache")

try:
    import cupy as cp
    from cupyx.scipy.special import erfcx as _cupy_erfcx

    _HAS_CUPY = True
except Exception:  # noqa: BLE001  # pragma: no cover
    cp = None
    _cupy_erfcx = None
    _HAS_CUPY = False

try:
    import numba  # noqa: F401

    _HAS_NUMBA = True
except Exception:  # noqa: BLE001  # pragma: no cover
    _HAS_NUMBA = False


def cupy_available() -> bool:
    """Return True if CuPy is installed and a CUDA GPU is accessible."""
    if not _HAS_CUPY:
        return False
    try:
        return int(cp.cuda.runtime.getDeviceCount()) > 0
    except Exception:  # noqa: BLE001
        return False


def numba_available() -> bool:
    """Return True if Numba is installed and importable."""
    return _HAS_NUMBA


def resolve_backend(backend: BackendName, work_size: int = 0) -> ResolvedBackend:
    """Resolve ``"auto" | "numpy" | "numba" | "cupy"`` to a concrete backend."""
    if backend == "numpy":
        return "numpy"
    if backend == "numba":
        if not numba_available():
            raise RuntimeError(
                "backend='numba' requested, but Numba is unavailable. "
                "Install with `pip install numba`."
            )
        return "numba"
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
        if numba_available():
            return "numba"
        return "numpy"
    raise ValueError(
        f"Unknown backend: {backend!r}. Expected 'auto', 'numpy', 'numba', or 'cupy'."
    )


def get_xp_and_erfcx(resolved: ResolvedBackend) -> tuple[Any, Any]:
    """Return ``(array_module, erfcx_func)`` for the resolved backend."""
    if resolved == "cupy":
        return cp, _cupy_erfcx
    return np, _scipy_erfcx


def to_host(arr: Any) -> np.ndarray:
    """Convert a NumPy or CuPy array to a host ``np.ndarray``."""
    if _HAS_CUPY and isinstance(arr, cp.ndarray):
        return cp.asnumpy(arr)
    return np.asarray(arr)
