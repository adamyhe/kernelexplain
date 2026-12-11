"""Output link functions and input affine preprocessing transforms."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np

LinkKind = Literal["identity", "affine", "expm1", "exp", "sigmoid", "custom"]


@dataclass(frozen=True)
class AffineTransform:
    """Per-feature affine preprocessing ``z = (x - shift) / scale``.

    Both input-space Integrated Gradients and distance-space DeepLIFT are
    mathematically invariant to per-feature affine scaling because
    ``(x_j - r_j) * df/dx_j == (z_xj - z_rj) * df/dz_j``.
    """

    shift: np.ndarray
    scale: np.ndarray

    def __post_init__(self) -> None:
        shift = np.asarray(self.shift, dtype=np.float64).ravel()
        scale = np.asarray(self.scale, dtype=np.float64).ravel()
        if shift.shape != scale.shape:
            raise ValueError(f"shift shape {shift.shape} != scale shape {scale.shape}.")
        if np.any(scale == 0.0):
            raise ValueError("AffineTransform scale cannot contain zeros.")
        object.__setattr__(self, "shift", shift)
        object.__setattr__(self, "scale", scale)

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (np.asarray(x, dtype=np.float64) - self.shift) / self.scale


@dataclass(frozen=True)
class OutputLink:
    """Scalar output transformation applied to the kernel machine's linear margin.

    Supported kinds:
    - ``"identity"``: ``y = f``
    - ``"affine"``: ``y = y_scale * f + y_center``
    - ``"expm1"``: ``y = expm1(y_scale * f + y_center)``
    - ``"exp"``: ``y = exp(y_scale * f + y_center)``
    - ``"sigmoid"``: ``y = 1 / (1 + exp(-(a * f + b)))`` (Platt scaling uses ``a = -probA, b = -probB``)
    - ``"custom"``: arbitrary callable ``func(f)`` (with optional ``deriv(f)``)
    """

    kind: LinkKind = "identity"
    y_scale: float = 1.0
    y_center: float = 0.0
    platt_a: float = 1.0
    platt_b: float = 0.0
    func: Callable[[np.ndarray], np.ndarray] | None = None
    deriv: Callable[[np.ndarray], np.ndarray] | None = None

    def apply(self, f_lin: np.ndarray) -> np.ndarray:
        z = np.asarray(f_lin, dtype=np.float64)
        if self.kind == "identity":
            return z
        if self.kind == "affine":
            return z * self.y_scale + self.y_center
        if self.kind == "expm1":
            return np.expm1(z * self.y_scale + self.y_center)
        if self.kind == "exp":
            return np.exp(z * self.y_scale + self.y_center)
        if self.kind == "sigmoid":
            logits = np.clip(self.platt_a * z + self.platt_b, -500.0, 500.0)
            return 1.0 / (1.0 + np.exp(-logits))
        if self.kind == "custom":
            if self.func is None:
                raise ValueError("OutputLink(kind='custom') requires func.")
            return np.asarray(self.func(z), dtype=np.float64)
        raise ValueError(f"Unknown output link kind: {self.kind!r}")

    def derivative(self, f_lin: np.ndarray) -> np.ndarray:
        z = np.asarray(f_lin, dtype=np.float64)
        if self.kind == "identity":
            return np.ones_like(z)
        if self.kind == "affine":
            return np.full_like(z, self.y_scale)
        if self.kind in ("expm1", "exp"):
            return self.y_scale * np.exp(z * self.y_scale + self.y_center)
        if self.kind == "sigmoid":
            p = self.apply(z)
            return self.platt_a * p * (1.0 - p)
        if self.kind == "custom":
            if self.deriv is not None:
                return np.asarray(self.deriv(z), dtype=np.float64)
            if self.func is None:
                raise ValueError("OutputLink(kind='custom') requires func.")
            eps = 1e-6
            return (np.asarray(self.func(z + eps)) - np.asarray(self.func(z - eps))) / (2.0 * eps)
        raise ValueError(f"Unknown output link kind: {self.kind!r}")

    def rescale_multiplier(self, f_x: np.ndarray, f_r: np.ndarray) -> np.ndarray:
        """Exact DeepLIFT / secant multiplier ``(link(f_x) - link(f_r)) / (f_x - f_r)``."""
        if self.kind == "identity":
            return np.ones_like(f_x, dtype=np.float64)
        if self.kind == "affine":
            return np.full_like(f_x, self.y_scale, dtype=np.float64)
        df = f_x - f_r
        dy = self.apply(f_x) - self.apply(f_r)
        safe_df = np.where(np.abs(df) > 1e-12, df, 1.0)
        return np.where(np.abs(df) > 1e-12, dy / safe_df, self.derivative(0.5 * (f_x + f_r)))
