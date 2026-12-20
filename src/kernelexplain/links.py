"""Output link functions and input affine preprocessing transforms."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np

LinkKind = Literal["identity", "affine", "expm1", "exp", "sigmoid", "ovr_sigmoid", "custom"]


def _normalize_link_param(val: float | np.ndarray) -> float | np.ndarray:
    if isinstance(val, (int, float, np.floating, np.integer)):
        return float(val)
    arr = np.ascontiguousarray(np.asarray(val, dtype=np.float64)).ravel()
    if arr.size == 1:
        return float(arr[0])
    return arr


def _broadcast_param(val: float | np.ndarray, z: np.ndarray) -> float | np.ndarray:
    if isinstance(val, np.ndarray):
        if z.ndim == 2 and val.ndim == 1:
            return val[None, :]
        return val
    return val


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
    """Output transformation applied to the kernel machine's linear margin.

    Supported kinds:
    - ``"identity"``: ``y = f``
    - ``"affine"``: ``y = y_scale * f + y_center``
    - ``"expm1"``: ``y = expm1(y_scale * f + y_center)``
    - ``"exp"``: ``y = exp(y_scale * f + y_center)``
    - ``"sigmoid"``: ``y = 1 / (1 + exp(-(a * f + b)))`` (supports scalar or per-output ``a, b``)
    - ``"ovr_sigmoid"``: row-normalized multiclass One-vs-Rest Platt sigmoid
      ``y_c = p_c / sum_k p_k`` where ``p_k = sigmoid(a_k * f_k + b_k)``
    - ``"custom"``: arbitrary callable ``func(f)`` (with optional ``deriv(f)``)
    """

    kind: LinkKind = "identity"
    y_scale: float | np.ndarray = 1.0
    y_center: float | np.ndarray = 0.0
    platt_a: float | np.ndarray = 1.0
    platt_b: float | np.ndarray = 0.0
    func: Callable[[np.ndarray], np.ndarray] | None = None
    deriv: Callable[[np.ndarray], np.ndarray] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "y_scale", _normalize_link_param(self.y_scale))
        object.__setattr__(self, "y_center", _normalize_link_param(self.y_center))
        object.__setattr__(self, "platt_a", _normalize_link_param(self.platt_a))
        object.__setattr__(self, "platt_b", _normalize_link_param(self.platt_b))

    @property
    def is_affine(self) -> bool:
        """True if the output link is identity or affine (linear in margin)."""
        return self.kind in ("identity", "affine")

    @property
    def is_coupled(self) -> bool:
        """True if output dimensions couple multiple margins (e.g. row-normalized OvR)."""
        return self.kind == "ovr_sigmoid"

    def apply(self, f_lin: np.ndarray) -> np.ndarray:
        z = np.asarray(f_lin, dtype=np.float64)
        if self.kind == "identity":
            return z
        if self.kind == "affine":
            return z * _broadcast_param(self.y_scale, z) + _broadcast_param(self.y_center, z)
        if self.kind == "expm1":
            return np.expm1(
                z * _broadcast_param(self.y_scale, z) + _broadcast_param(self.y_center, z)
            )
        if self.kind == "exp":
            return np.exp(
                z * _broadcast_param(self.y_scale, z) + _broadcast_param(self.y_center, z)
            )
        if self.kind == "sigmoid":
            a = _broadcast_param(self.platt_a, z)
            b = _broadcast_param(self.platt_b, z)
            logits = np.clip(a * z + b, -500.0, 500.0)
            return 1.0 / (1.0 + np.exp(-logits))
        if self.kind == "ovr_sigmoid":
            a = _broadcast_param(self.platt_a, z)
            b = _broadcast_param(self.platt_b, z)
            logits = np.clip(a * z + b, -500.0, 500.0)
            p = 1.0 / (1.0 + np.exp(-logits))
            if p.ndim == 1:
                s = float(np.sum(p))
                return p / s if s != 0.0 else np.zeros_like(p)
            row_sums = np.sum(p, axis=-1, keepdims=True)
            out = np.zeros_like(p)
            np.divide(p, row_sums, out=out, where=row_sums != 0.0)
            return out
        if self.kind == "custom":
            if self.func is None:
                raise ValueError("OutputLink(kind='custom') requires func.")
            return np.asarray(self.func(z), dtype=np.float64)
        raise ValueError(f"Unknown output link kind: {self.kind!r}")

    def derivative(self, f_lin: np.ndarray) -> np.ndarray:
        """Elementwise derivative ``dy_c / df_c`` for uncoupled scalar output links."""
        if self.is_coupled:
            raise ValueError(
                f"OutputLink(kind={self.kind!r}) couples multiple outputs; use jacobian() instead."
            )
        z = np.asarray(f_lin, dtype=np.float64)
        if self.kind == "identity":
            return np.ones_like(z)
        if self.kind == "affine":
            ys = _broadcast_param(self.y_scale, z)
            return np.broadcast_to(np.asarray(ys, dtype=np.float64), z.shape).copy()
        if self.kind in ("expm1", "exp"):
            ys = _broadcast_param(self.y_scale, z)
            yc = _broadcast_param(self.y_center, z)
            return ys * np.exp(z * ys + yc)
        if self.kind == "sigmoid":
            a = _broadcast_param(self.platt_a, z)
            p = self.apply(z)
            return a * p * (1.0 - p)
        if self.kind == "custom":
            if self.deriv is not None:
                return np.asarray(self.deriv(z), dtype=np.float64)
            if self.func is None:
                raise ValueError("OutputLink(kind='custom') requires func.")
            eps = 1e-6
            return (np.asarray(self.func(z + eps)) - np.asarray(self.func(z - eps))) / (2.0 * eps)
        raise ValueError(f"Unknown output link kind: {self.kind!r}")

    def jacobian(self, f_lin: np.ndarray) -> np.ndarray:
        """Full output Jacobian ``J[B, C, C]`` where ``J[b, c, k] = dy[b, c] / df[b, k]``."""
        z = np.asarray(f_lin, dtype=np.float64)
        if z.ndim == 1:
            z = z[None, :]
        n_b, n_c = z.shape
        if self.kind == "ovr_sigmoid":
            a = _broadcast_param(self.platt_a, z)
            b = _broadcast_param(self.platt_b, z)
            logits = np.clip(a * z + b, -500.0, 500.0)
            p = 1.0 / (1.0 + np.exp(-logits))
            dp = a * p * (1.0 - p)
            row_sums = np.sum(p, axis=1, keepdims=True)
            safe_s = np.where(row_sums != 0.0, row_sums, 1.0)
            p_norm = np.where(row_sums != 0.0, p / safe_s, 0.0)
            eye = np.eye(n_c, dtype=np.float64)[None, :, :]
            return np.where(
                row_sums[:, :, None] != 0.0,
                (eye - p_norm[:, :, None]) * (dp / safe_s)[:, None, :],
                0.0,
            )
        d = self.derivative(z)
        jac = np.zeros((n_b, n_c, n_c), dtype=np.float64)
        idx = np.arange(n_c)
        jac[:, idx, idx] = d
        return jac

    def rescale_multiplier(self, f_x: np.ndarray, f_r: np.ndarray) -> np.ndarray:
        """Exact DeepLIFT / secant multiplier ``(link(f_x) - link(f_r)) / (f_x - f_r)``."""
        if self.is_coupled:
            raise ValueError(
                f"Elementwise secant rescaling is undefined for coupled multi-class link "
                f"{self.kind!r}; use method='ig' (exact path Jacobian) or space='linear'."
            )
        if self.kind == "identity":
            return np.ones_like(f_x, dtype=np.float64)
        if self.kind == "affine":
            ys = _broadcast_param(self.y_scale, f_x)
            return np.broadcast_to(np.asarray(ys, dtype=np.float64), f_x.shape).copy()
        df = f_x - f_r
        dy = self.apply(f_x) - self.apply(f_r)
        safe_df = np.where(np.abs(df) > 1e-12, df, 1.0)
        return np.where(np.abs(df) > 1e-12, dy / safe_df, self.derivative(0.5 * (f_x + f_r)))
