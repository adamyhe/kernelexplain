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


@dataclass
class KernelEnsemble:
    """Weighted additive ensemble of :class:`KernelModel` instances.

    Predicts ``f(x) = intercept + sum_m weights[m] * models[m].predict_2d(x)``.
    Because Integrated Gradients, DeepLIFT, interventional Shapley, and single-pass ISM
    are all linear in the explained function, exact attributions decompose directly as
    ``sum_m weights[m] * attr(models[m])``.
    """

    models: tuple[KernelModel, ...]
    weights: np.ndarray | None = None
    intercept: np.ndarray | None = None
    feature_names: tuple[str, ...] | None = None
    output_names: tuple[str, ...] | None = None
    squeeze_output: bool = True

    def __post_init__(self) -> None:
        raw_models = tuple(self.models)
        if not raw_models:
            raise ValueError("KernelEnsemble requires at least one model.")

        if self.weights is None:
            raw_w = np.ones(len(raw_models), dtype=np.float64)
        else:
            raw_w = np.ascontiguousarray(self.weights, dtype=np.float64).ravel()
            if raw_w.shape[0] != len(raw_models):
                raise ValueError(
                    f"weights length {raw_w.shape[0]} != number of models {len(raw_models)}."
                )

        # Flatten nested KernelEnsembles so .models is always flat tuple[KernelModel, ...]
        flat_models: list[KernelModel] = []
        flat_weights: list[float] = []
        extra_intercept: np.ndarray | None = None
        for m, w in zip(raw_models, raw_w):
            if isinstance(m, KernelEnsemble):
                for sub_m, sub_w in zip(m.models, m.weights):
                    flat_models.append(sub_m)
                    flat_weights.append(float(w * sub_w))
                b_contrib = float(w) * m.intercept
                extra_intercept = (
                    b_contrib.copy() if extra_intercept is None else extra_intercept + b_contrib
                )
            elif isinstance(m, KernelModel):
                flat_models.append(m)
                flat_weights.append(float(w))
            else:
                raise TypeError(
                    f"KernelEnsemble members must be KernelModel or KernelEnsemble, got {type(m).__name__!r}."
                )

        first = flat_models[0]
        for m in flat_models[1:]:
            if m.n_features != first.n_features:
                raise ValueError(
                    f"All ensemble members must have the same n_features "
                    f"({first.n_features} != {m.n_features})."
                )
            if m.n_outputs != first.n_outputs:
                raise ValueError(
                    f"All ensemble members must have the same n_outputs "
                    f"({first.n_outputs} != {m.n_outputs})."
                )

        self.models = tuple(flat_models)
        self.weights = np.ascontiguousarray(flat_weights, dtype=np.float64)

        if self.intercept is None:
            b = np.zeros(first.n_outputs, dtype=np.float64)
        else:
            b = np.ascontiguousarray(self.intercept, dtype=np.float64).ravel()
            if b.shape[0] != first.n_outputs:
                raise ValueError(f"intercept length {b.shape[0]} != n_outputs {first.n_outputs}.")
        if extra_intercept is not None:
            b = b + extra_intercept
        self.intercept = b

        if self.feature_names is None:
            self.feature_names = first.feature_names
        if self.output_names is None:
            self.output_names = first.output_names

    @property
    def n_models(self) -> int:
        return len(self.models)

    @property
    def n_support(self) -> int:
        return sum(m.n_support for m in self.models)

    @property
    def n_features(self) -> int:
        return self.models[0].n_features

    @property
    def n_outputs(self) -> int:
        return self.models[0].n_outputs

    @property
    def sv_dtype(self) -> np.dtype:
        if all(m.sv_dtype == np.float32 for m in self.models):
            return np.dtype(np.float32)
        return np.dtype(np.float64)

    def predict_linear(self, x: np.ndarray) -> np.ndarray:
        """Evaluate weighted sum of member linear margins ``[N, C]`` (always 2D)."""
        arr = np.asarray(x, dtype=np.float64)
        n_q = 1 if arr.ndim == 1 else arr.shape[0]
        out = np.broadcast_to(self.intercept[None, :], (n_q, self.n_outputs)).copy()
        for m, w in zip(self.models, self.weights):
            out += float(w) * m.predict_linear(x)
        return out

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Evaluate full ensemble predictions; squeezed to ``[N]`` if single-output."""
        arr = np.asarray(x, dtype=np.float64)
        n_q = 1 if arr.ndim == 1 else arr.shape[0]
        out = np.broadcast_to(self.intercept[None, :], (n_q, self.n_outputs)).copy()
        for m, w in zip(self.models, self.weights):
            out += float(w) * m.output_link.apply(m.predict_linear(x))
        if self.squeeze_output and self.n_outputs == 1:
            return out[:, 0]
        return out
