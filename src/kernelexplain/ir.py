"""Unified intermediate representation (IR) for kernel machines."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from kernelexplain.links import AffineTransform, OutputLink

KernelKind = Literal[
    "linear",
    "rbf",
    "poly",
    "sigmoid",
    "laplacian",
    "rational_quadratic",
    "matern",
]


@dataclass(frozen=True)
class KernelSpec:
    """Kernel specification for a kernel machine ``K(x, s) = scale * g(sum_j h_j(x_j, s_j))``.

    - ``"linear"``: ``scale * (x . s)``
    - ``"rbf"``: ``scale * exp(-gamma * sum_j w_j (x_j - s_j)^2)``
    - ``"poly"``: ``scale * (gamma * (x . s) + coef0)^degree``
    - ``"sigmoid"``: ``scale * tanh(gamma * (x . s) + coef0)``
    - ``"laplacian"``: ``scale * exp(-gamma * sum_j w_j |x_j - s_j|)``
    - ``"rational_quadratic"``: ``scale * (1 + sum_j w_j (x_j - s_j)^2 / (2 * alpha * length_scale^2))^(-alpha)``
    - ``"matern"``: Matérn kernel with ``nu in {0.5, 1.5, 2.5}`` on scaled Euclidean distance
      ``r = sqrt(sum_j w_j (x_j - s_j)^2) / length_scale``
    """

    kind: KernelKind
    gamma: float = 1.0
    coef0: float = 0.0
    degree: int = 3
    length_scale: float = 1.0
    alpha: float = 1.0
    nu: float = 1.5
    scale: float = 1.0
    feature_weights: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.kind == "matern" and self.nu not in (0.5, 1.5, 2.5):
            raise ValueError(f"Matérn kernel supports nu in (0.5, 1.5, 2.5), got {self.nu}.")
        if self.feature_weights is not None:
            w = np.ascontiguousarray(self.feature_weights, dtype=np.float64).ravel()
            if np.any(w < 0.0):
                raise ValueError("feature_weights must be non-negative.")
            object.__setattr__(self, "feature_weights", w)

    def eval_gram(self, x: np.ndarray, s: np.ndarray) -> np.ndarray:
        """Evaluate kernel matrix ``K[len(x), len(s)]`` in float64 (with fp32 GEMM if ``s`` is fp32)."""
        use_f32 = np.asarray(s).dtype == np.float32
        gemm_dt = np.float32 if use_f32 else np.float64
        x_g = np.asarray(x, dtype=gemm_dt)
        s_g = np.asarray(s, dtype=gemm_dt)

        if self.kind in ("linear", "poly", "sigmoid"):
            dot = np.asarray(x_g @ s_g.T, dtype=np.float64)
            if self.kind == "linear":
                return self.scale * dot
            if self.kind == "poly":
                return self.scale * np.power(self.gamma * dot + self.coef0, self.degree)
            return self.scale * np.tanh(self.gamma * dot + self.coef0)

        if self.kind == "laplacian":
            # |x - s| L1 distance with optional per-feature weights
            diff = np.abs(x_g[:, None, :].astype(np.float64) - s_g[None, :, :].astype(np.float64))
            if self.feature_weights is not None:
                d1 = np.einsum("nsd,d->ns", diff, self.feature_weights)
            else:
                d1 = np.sum(diff, axis=2)
            return self.scale * np.exp(-self.gamma * d1)

        # Weighted squared Euclidean distance for RBF, RQ, Matérn
        if self.feature_weights is not None:
            sw = np.sqrt(self.feature_weights).astype(gemm_dt)
            xw = x_g * sw
            sw_s = s_g * sw
            d2 = (
                np.sum(xw.astype(np.float64) ** 2, axis=1, keepdims=True)
                + np.sum(sw_s.astype(np.float64) ** 2, axis=1)[None, :]
                - 2.0 * np.asarray(xw @ sw_s.T, dtype=np.float64)
            )
        else:
            d2 = (
                np.sum(x_g.astype(np.float64) ** 2, axis=1, keepdims=True)
                + np.sum(s_g.astype(np.float64) ** 2, axis=1)[None, :]
                - 2.0 * np.asarray(x_g @ s_g.T, dtype=np.float64)
            )
        np.maximum(d2, 0.0, out=d2)

        if self.kind == "rbf":
            return self.scale * np.exp(-self.gamma * d2)
        if self.kind == "rational_quadratic":
            denom = 2.0 * self.alpha * (self.length_scale**2)
            return self.scale * np.power(1.0 + d2 / denom, -self.alpha)
        if self.kind == "matern":
            r = np.sqrt(d2) / self.length_scale
            if self.nu == 0.5:
                return self.scale * np.exp(-r)
            if self.nu == 1.5:
                s3 = np.sqrt(3.0) * r
                return self.scale * (1.0 + s3) * np.exp(-s3)
            s5 = np.sqrt(5.0) * r
            return self.scale * (1.0 + s5 + (5.0 / 3.0) * r * r) * np.exp(-s5)

        raise ValueError(f"Unsupported kernel kind: {self.kind!r}")


@dataclass
class KernelModel:
    """Backend-agnostic representation of any kernel SVM / SVR / KRR / GP model.

    All models predict ``f_lin(x) = intercept + K(z(x), support_vectors) @ dual_coef.T``
    followed by ``output_link.apply(f_lin(x))``, where ``z(x)`` is an optional affine
    input scaler (e.g., ``StandardScaler`` from an ``sklearn.pipeline.Pipeline``).
    """

    support_vectors: np.ndarray
    dual_coef: np.ndarray
    intercept: np.ndarray
    kernel: KernelSpec
    input_transform: AffineTransform | None = None
    output_link: OutputLink = field(default_factory=OutputLink)
    feature_names: tuple[str, ...] | None = None
    output_names: tuple[str, ...] | None = None
    squeeze_output: bool = True

    def __post_init__(self) -> None:
        sv_arr = np.asarray(self.support_vectors)
        sv_dt = np.float32 if sv_arr.dtype == np.float32 else np.float64
        self.support_vectors = np.ascontiguousarray(sv_arr, dtype=sv_dt)
        if self.support_vectors.ndim != 2:
            raise ValueError(
                f"support_vectors must be 2D (n_sv, n_features), got {self.support_vectors.shape}."
            )
        dc = np.ascontiguousarray(self.dual_coef, dtype=np.float64)
        if dc.ndim == 1:
            dc = dc[None, :]
        if dc.ndim != 2 or dc.shape[1] != self.support_vectors.shape[0]:
            raise ValueError(
                f"dual_coef shape {dc.shape} incompatible with n_sv={self.support_vectors.shape[0]}."
            )
        self.dual_coef = dc

        b = np.ascontiguousarray(self.intercept, dtype=np.float64).ravel()
        if b.shape[0] != self.dual_coef.shape[0]:
            raise ValueError(
                f"intercept length {b.shape[0]} != n_outputs {self.dual_coef.shape[0]}."
            )
        self.intercept = b

        if self.kernel.feature_weights is not None and (
            self.kernel.feature_weights.shape[0] != self.n_features
        ):
            raise ValueError(
                f"feature_weights length {self.kernel.feature_weights.shape[0]} "
                f"!= n_features {self.n_features}."
            )

    @property
    def sv_dtype(self) -> np.dtype:
        return self.support_vectors.dtype

    @property
    def n_support(self) -> int:
        return int(self.support_vectors.shape[0])

    @property
    def n_features(self) -> int:
        return int(self.support_vectors.shape[1])

    @property
    def n_outputs(self) -> int:
        return int(self.dual_coef.shape[0])

    def transform_inputs(self, x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :]
        if arr.shape[1] != self.n_features:
            raise ValueError(f"Expected {self.n_features} features, got {arr.shape[1]}.")
        if self.input_transform is not None:
            return self.input_transform.transform(arr)
        return arr

    def predict_linear(self, x: np.ndarray) -> np.ndarray:
        """Evaluate raw linear-margin predictions ``[N, C]`` (always 2D)."""
        z = self.transform_inputs(x)
        k_mat = self.kernel.eval_gram(z, self.support_vectors)
        return k_mat @ self.dual_coef.T + self.intercept[None, :]

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Evaluate full predictions (applying ``output_link``); squeezed to ``[N]`` if single-output."""
        out = self.output_link.apply(self.predict_linear(x))
        if self.squeeze_output and self.n_outputs == 1:
            return out[:, 0]
        return out
