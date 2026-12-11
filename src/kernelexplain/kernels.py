"""Exact closed-form Integrated Gradients and DeepLIFT attribution for kernel machines.

Vectorized into batched BLAS GEMMs across queries/references with parallel Numba CPU
kernels and optional fused CuPy CUDA GPU kernels.
"""

from __future__ import annotations

import math
from typing import Any, Literal

import numpy as np

from kernelexplain.adapters import to_kernel_model
from kernelexplain.backends import BackendName, ResolvedBackend, get_xp, resolve_backend, to_host
from kernelexplain.backends.numba import (
    laplacian_deeplift_batch_numba,
    laplacian_ig_batch_numba,
    poly_shapley_batch_numba,
    product_shapley_batch_numba,
    radial_gl_weights_numba,
    rbf_ig_weights_numba,
)
from kernelexplain.ir import KernelModel, KernelSpec

ExplainMethod = Literal["ig", "deeplift", "shapley"]
AttrSpace = Literal["output", "linear"]

# Precomputed 32-point Gauss-Legendre nodes/weights on [0, 1] for smooth radial kernels (RQ, Matérn)
_GL_X, _GL_W = np.polynomial.legendre.leggauss(32)
_GL_T = np.ascontiguousarray(0.5 * (_GL_X + 1.0), dtype=np.float64)
_GL_WT = np.ascontiguousarray(0.5 * _GL_W, dtype=np.float64)

_SHAPLEY_GL_CACHE: dict[int, tuple[np.ndarray, np.ndarray]] = {}
_POLY_SHAPLEY_CACHE: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}


def _get_shapley_gl(n_feat: int) -> tuple[np.ndarray, np.ndarray]:
    """Return cached Gauss-Legendre nodes/weights on ``[0, 1]`` for product-kernel Shapley."""
    n_gl = max(1, min((n_feat + 1) // 2, 64))
    cached = _SHAPLEY_GL_CACHE.get(n_gl)
    if cached is None:
        nodes, weights = np.polynomial.legendre.leggauss(n_gl)
        cached = (
            np.ascontiguousarray(0.5 * (nodes + 1.0), dtype=np.float64),
            np.ascontiguousarray(0.5 * weights, dtype=np.float64),
        )
        _SHAPLEY_GL_CACHE[n_gl] = cached
    return cached


def _get_poly_shapley_tables(
    degree: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return cached ``(gl_t, gl_wt, c_bern, binom)`` for exact degree-p polynomial Shapley."""
    cached = _POLY_SHAPLEY_CACHE.get(degree)
    if cached is not None:
        return cached
    n_gl = max(1, (degree + 1) // 2)
    nodes, weights = np.polynomial.legendre.leggauss(n_gl)
    gl_t = np.ascontiguousarray(0.5 * (nodes + 1.0), dtype=np.float64)
    gl_wt = np.ascontiguousarray(0.5 * weights, dtype=np.float64)

    # Bernoulli(t) cumulant polynomials c_r(t) via c_{r+1}(t) = t(1-t) * c_r'(t)
    c_bern = np.zeros((n_gl, degree), dtype=np.float64)
    poly = np.array([0.0, 1.0], dtype=np.float64)
    for r in range(1, degree):
        if r > 1:
            dp = np.arange(1, poly.shape[0], dtype=np.float64) * poly[1:]
            poly = np.convolve(dp, np.array([0.0, 1.0, -1.0], dtype=np.float64))
        for q_idx in range(n_gl):
            c_bern[q_idx, r - 1] = float(np.polyval(poly[::-1], float(gl_t[q_idx])))

    binom = np.zeros((degree + 1, degree + 1), dtype=np.float64)
    for p in range(degree + 1):
        for k in range(p + 1):
            binom[p, k] = float(math.comb(p, k))

    cached = (gl_t, gl_wt, np.ascontiguousarray(c_bern), np.ascontiguousarray(binom))
    _POLY_SHAPLEY_CACHE[degree] = cached
    return cached


def _kernel_g_and_deriv_xp(spec: KernelSpec, u: Any, xp: Any) -> tuple[Any, Any]:
    """Return ``(K(u), dK/du)`` on array module ``xp`` (NumPy or CuPy)."""
    if spec.kind == "linear":
        return spec.scale * u, xp.full_like(u, spec.scale, dtype=xp.float64)
    if spec.kind == "poly":
        lin = spec.gamma * u + spec.coef0
        val = spec.scale * xp.power(lin, spec.degree)
        if spec.degree == 0:
            der = xp.zeros_like(u, dtype=xp.float64)
        else:
            der = spec.scale * spec.degree * spec.gamma * xp.power(lin, spec.degree - 1)
        return val, der
    if spec.kind == "sigmoid":
        th = xp.tanh(spec.gamma * u + spec.coef0)
        return spec.scale * th, spec.scale * spec.gamma * (1.0 - th * th)
    if spec.kind in ("rbf", "laplacian"):
        ex = xp.exp(-spec.gamma * u)
        return spec.scale * ex, -spec.scale * spec.gamma * ex
    if spec.kind == "rational_quadratic":
        denom = 2.0 * spec.alpha * (spec.length_scale**2)
        base = 1.0 + u / denom
        val = spec.scale * xp.power(base, -spec.alpha)
        der = -spec.scale * (spec.alpha / denom) * xp.power(base, -spec.alpha - 1.0)
        return val, der
    if spec.kind == "matern":
        ell2 = spec.length_scale**2
        r = xp.sqrt(xp.maximum(u, 0.0)) / spec.length_scale
        if spec.nu == 0.5:
            ex = xp.exp(-r)
            val = spec.scale * ex
            safe_r = xp.where(r > 1e-12, r, 1.0)
            der = xp.where(r > 1e-12, -spec.scale * ex / (2.0 * ell2 * safe_r), 0.0)
            return val, der
        if spec.nu == 1.5:
            s3 = float(np.sqrt(3.0)) * r
            ex = xp.exp(-s3)
            val = spec.scale * (1.0 + s3) * ex
            der = -spec.scale * (1.5 / ell2) * ex
            return val, der
        s5 = float(np.sqrt(5.0)) * r
        ex = xp.exp(-s5)
        val = spec.scale * (1.0 + s5 + (5.0 / 3.0) * r * r) * ex
        der = -spec.scale * (5.0 / (6.0 * ell2)) * (1.0 + s5) * ex
        return val, der
    raise ValueError(f"Unsupported kernel kind: {spec.kind!r}")


def _secant_multiplier_xp(spec: KernelSpec, u_x: Any, u_r: Any, xp: Any) -> Any:
    """Exact DeepLIFT secant multiplier ``(K(u_x) - K(u_r)) / (u_x - u_r)`` on ``xp``."""
    if spec.kind == "linear":
        return xp.full_like(u_x, spec.scale, dtype=xp.float64)
    k_x, _ = _kernel_g_and_deriv_xp(spec, u_x, xp)
    k_r, _ = _kernel_g_and_deriv_xp(spec, u_r, xp)
    du = u_x - u_r
    safe_du = xp.where(xp.abs(du) > 1e-12, du, 1.0)
    _, der_mid = _kernel_g_and_deriv_xp(spec, 0.5 * (u_x + u_r), xp)
    return xp.where(xp.abs(du) > 1e-12, (k_x - k_r) / safe_du, der_mid)


# Keep NumPy helper aliases for internal callers (e.g. sequence.py)
def _kernel_g_and_deriv(spec: KernelSpec, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return _kernel_g_and_deriv_xp(spec, u, np)


def _secant_multiplier(spec: KernelSpec, u_x: np.ndarray, u_r: np.ndarray) -> np.ndarray:
    return _secant_multiplier_xp(spec, u_x, u_r, np)


def _explain_batch_linear_xp(
    km: KernelModel,
    z_x: Any,
    z_r: Any,
    sv: Any,
    dc: Any,
    intercept: Any,
    w_vec: Any | None,
    sv_w2: Any | None,
    method: ExplainMethod,
    resolved: ResolvedBackend,
    xp: Any,
) -> tuple[Any, Any, Any]:
    """Compute exact linear-space attributions for a batch ``(B, D)`` on ``xp``.

    Returns ``(attr[B, C, D], f_x[B, C], f_r[B, C])`` on ``xp``.
    """
    spec = km.kernel
    n_b, n_feat = z_x.shape
    n_out = dc.shape[0]
    delta = z_x - z_r  # (B, D)

    # 1. Dot-product kernels
    if spec.kind in ("linear", "poly", "sigmoid"):
        if method == "shapley" and spec.kind == "poly" and spec.degree >= 3:
            if spec.degree == 3:
                # Exact 4-GEMM closed-form cubic polynomial interventional Shapley
                u_x = z_x @ sv.T
                u_r = z_r @ sv.T
                zx_lin = spec.gamma * u_x + spec.coef0
                zr_lin = spec.gamma * u_r + spec.coef0
                k_x = spec.scale * (zx_lin * zx_lin * zx_lin)
                k_r = spec.scale * (zr_lin * zr_lin * zr_lin)
                f_x = k_x @ dc.T + intercept[None, :]
                f_r = k_r @ dc.T + intercept[None, :]
                g_delta = spec.gamma * delta
                g_delta2 = g_delta * g_delta
                s1 = g_delta @ sv.T
                sv2 = sv * sv
                s2 = g_delta2 @ sv2.T
                w_lin = spec.scale * (3.0 * zr_lin * zr_lin + 3.0 * zr_lin * s1 + s1 * s1 + 0.5 * s2)
                w_quad = (-0.5 * spec.scale) * s1
                attr = xp.empty((n_b, n_out, n_feat), dtype=xp.float64)
                for c in range(n_out):
                    dc_c = dc[c][None, :]
                    attr[:, c, :] = ((w_lin * dc_c) @ sv) * g_delta + ((w_quad * dc_c) @ sv2) * g_delta2
                return attr, f_x, f_r

            gl_t, gl_wt, c_bern, binom = _get_poly_shapley_tables(spec.degree)
            a_cpu, fx_cpu, fr_cpu = poly_shapley_batch_numba(
                spec.gamma,
                spec.coef0,
                spec.degree,
                spec.scale,
                km.support_vectors,
                km.dual_coef,
                km.intercept,
                np.ascontiguousarray(to_host(z_x), dtype=np.float64),
                np.ascontiguousarray(to_host(z_r), dtype=np.float64),
                gl_t,
                gl_wt,
                c_bern,
                binom,
            )
            return a_cpu, fx_cpu, fr_cpu

        # Exact IG == exact DeepLIFT (and exact Shapley for linear & poly degree <= 2)
        u_x = z_x @ sv.T  # (B, n_sv)
        u_r = z_r @ sv.T  # (B, n_sv)
        k_x, _ = _kernel_g_and_deriv_xp(spec, u_x, xp)
        k_r, _ = _kernel_g_and_deriv_xp(spec, u_r, xp)
        f_x = k_x @ dc.T + intercept[None, :]  # (B, C)
        f_r = k_r @ dc.T + intercept[None, :]  # (B, C)
        mult = _secant_multiplier_xp(spec, u_x, u_r, xp)  # (B, n_sv)

        attr = xp.empty((n_b, n_out, n_feat), dtype=xp.float64)
        for c in range(n_out):
            attr[:, c, :] = ((mult * dc[c][None, :]) @ sv) * delta
        return attr, f_x, f_r

    # 2. Exact interventional Shapley for product kernels (RBF & Laplacian, isotropic & ARD)
    if method == "shapley" and spec.kind in ("rbf", "laplacian"):
        gl_t, gl_wt = _get_shapley_gl(n_feat)
        is_l1 = spec.kind == "laplacian"
        if resolved == "cupy":
            from kernelexplain.backends.cupy import product_shapley_batch_cupy

            return product_shapley_batch_cupy(
                is_l1, spec.gamma, spec.scale, sv, dc, intercept, w_vec, z_x, z_r, gl_t, gl_wt
            )
        w_host = (
            np.ones(n_feat, dtype=np.float64)
            if spec.feature_weights is None
            else spec.feature_weights
        )
        return product_shapley_batch_numba(
            is_l1,
            spec.gamma,
            spec.scale,
            km.support_vectors,
            km.dual_coef,
            km.intercept,
            w_host,
            np.ascontiguousarray(z_x, dtype=np.float64),
            np.ascontiguousarray(z_r, dtype=np.float64),
            gl_t,
            gl_wt,
        )

    # 3. Laplacian (L1) kernel (IG & DeepLIFT)
    if spec.kind == "laplacian":
        if method == "ig":
            w_host = (
                np.ones(n_feat, dtype=np.float64)
                if spec.feature_weights is None
                else spec.feature_weights
            )
            a_cpu, fx_cpu, fr_cpu = laplacian_ig_batch_numba(
                spec.gamma,
                spec.scale,
                km.support_vectors,
                km.dual_coef,
                km.intercept,
                w_host,
                np.ascontiguousarray(to_host(z_x), dtype=np.float64),
                np.ascontiguousarray(to_host(z_r), dtype=np.float64),
            )
            return xp.asarray(a_cpu), xp.asarray(fx_cpu), xp.asarray(fr_cpu)

        if resolved == "cupy":
            from kernelexplain.backends.cupy import laplacian_deeplift_batch_cupy

            return laplacian_deeplift_batch_cupy(
                spec.gamma, spec.scale, sv, dc, intercept, w_vec, z_x, z_r
            )

        w_host = (
            np.ones(n_feat, dtype=np.float64)
            if spec.feature_weights is None
            else spec.feature_weights
        )
        return laplacian_deeplift_batch_numba(
            spec.gamma,
            spec.scale,
            km.support_vectors,
            km.dual_coef,
            km.intercept,
            w_host,
            np.ascontiguousarray(z_x, dtype=np.float64),
            np.ascontiguousarray(z_r, dtype=np.float64),
        )

    # 3. Weighted squared-Euclidean radial kernels: RBF, Rational Quadratic, Matérn
    assert sv_w2 is not None
    w_delta = delta if w_vec is None else (delta * w_vec[None, :])
    z_x_w = z_x if w_vec is None else (z_x * w_vec[None, :])
    z_r_w = z_r if w_vec is None else (z_r * w_vec[None, :])

    a_vec = xp.sum(delta * w_delta, axis=1)  # (B,)
    x_norm2 = xp.sum(z_x * z_x_w, axis=1)  # (B,)
    r_norm2 = xp.sum(z_r * z_r_w, axis=1)  # (B,)

    c_mat = xp.maximum(r_norm2[:, None] + sv_w2[None, :] - 2.0 * (z_r_w @ sv.T), 0.0)
    dx2_mat = xp.maximum(x_norm2[:, None] + sv_w2[None, :] - 2.0 * (z_x_w @ sv.T), 0.0)

    k_x, _ = _kernel_g_and_deriv_xp(spec, dx2_mat, xp)
    k_r, _ = _kernel_g_and_deriv_xp(spec, c_mat, xp)
    f_x = k_x @ dc.T + intercept[None, :]
    f_r = k_r @ dc.T + intercept[None, :]

    active = (a_vec > 1e-24)[:, None]  # (B, 1)

    if method == "deeplift":
        mult = _secant_multiplier_xp(spec, dx2_mat, c_mat, xp)  # (B, n_sv)
        xr_sum = z_x + z_r  # (B, D)
        attr = xp.empty((n_b, n_out, n_feat), dtype=xp.float64)
        for c in range(n_out):
            dm = mult * dc[c][None, :]  # (B, n_sv)
            sum_dm = xp.sum(dm, axis=1, keepdims=True)  # (B, 1)
            dm_sv = dm @ sv  # (B, D)
            raw = (xr_sum * sum_dm - 2.0 * dm_sv) * w_delta
            attr[:, c, :] = xp.where(active, raw, 0.0)
        return attr, f_x, f_r

    # method == "ig": exact cancellation-free B_mat via one GEMM (w_delta @ sv.T)
    b_mat = 2.0 * (xp.sum(z_r * w_delta, axis=1)[:, None] - (w_delta @ sv.T))

    if spec.kind == "rbf":
        if resolved == "cupy":
            from kernelexplain.backends.cupy import rbf_ig_weights_cupy

            w0, w1_dc = rbf_ig_weights_cupy(
                spec.gamma, spec.scale, a_vec, b_mat, c_mat, k_r, k_x, dc
            )
        else:
            w0, w1_dc = rbf_ig_weights_numba(
                spec.gamma, spec.scale, a_vec, b_mat, c_mat, k_r, k_x, dc
            )
    else:
        if resolved == "cupy":
            from kernelexplain.backends.cupy import radial_gl_weights_cupy

            w0, w1_dc = radial_gl_weights_cupy(
                spec.kind,
                spec.scale,
                spec.length_scale,
                spec.alpha,
                spec.nu,
                a_vec,
                b_mat,
                c_mat,
                dc,
                _GL_T,
                _GL_WT,
            )
        else:
            w0, w1_dc = radial_gl_weights_numba(
                spec.kind,
                spec.scale,
                spec.length_scale,
                spec.alpha,
                spec.nu,
                a_vec,
                b_mat,
                c_mat,
                dc,
                _GL_T,
                _GL_WT,
            )

    attr = xp.empty((n_b, n_out, n_feat), dtype=xp.float64)
    for c in range(n_out):
        dc_c = dc[c]  # (n_sv,)
        dc_w0 = w0 * dc_c[None, :]  # (B, n_sv)
        term_r = xp.sum(dc_w0, axis=1, keepdims=True) * z_r
        term_sv = dc_w0 @ sv  # (B, D)
        term_d = w1_dc[:, c : c + 1] * delta
        raw = (term_r - term_sv + term_d) * w_delta
        attr[:, c, :] = xp.where(active, raw, 0.0)
    return attr, f_x, f_r


def _normalize_references(
    reference: str | np.ndarray | None,
    x_arr: np.ndarray,
    km: KernelModel,
) -> np.ndarray:
    """Normalize ``reference`` to raw-input array of shape ``(N, K, D)``."""
    n_q, n_feat = x_arr.shape
    if reference is None:
        return np.zeros((n_q, 1, n_feat), dtype=np.float64)
    if isinstance(reference, str):
        if reference == "zero":
            return np.zeros((n_q, 1, n_feat), dtype=np.float64)
        if reference == "mean":
            sv_mean = np.mean(km.support_vectors, axis=0)
            if km.input_transform is not None:
                sv_mean = sv_mean * km.input_transform.scale + km.input_transform.shift
            return np.broadcast_to(sv_mean[None, None, :], (n_q, 1, n_feat)).copy()
        raise ValueError(
            f"Unknown string reference {reference!r}. Use 'zero', 'mean', or pass an array."
        )

    ref = np.asarray(reference, dtype=np.float64)
    if ref.ndim == 1:
        if ref.shape[0] != n_feat:
            raise ValueError(f"1D reference length {ref.shape[0]} != n_features {n_feat}.")
        return np.broadcast_to(ref[None, None, :], (n_q, 1, n_feat)).copy()
    if ref.ndim == 2:
        if ref.shape[1] != n_feat:
            raise ValueError(f"2D reference width {ref.shape[1]} != n_features {n_feat}.")
        if ref.shape[0] == 1:
            return np.broadcast_to(ref[None, :, :], (n_q, 1, n_feat)).copy()
        return np.broadcast_to(ref[None, :, :], (n_q, ref.shape[0], n_feat)).copy()
    if ref.ndim == 3:
        if ref.shape[0] != n_q or ref.shape[2] != n_feat or ref.shape[1] < 1:
            raise ValueError(
                f"3D reference must have shape ({n_q}, K>=1, {n_feat}), got {ref.shape}."
            )
        return np.ascontiguousarray(ref, dtype=np.float64)
    raise ValueError(f"Reference array must be 1D, 2D, or 3D; got shape {ref.shape}.")


def explain(
    model: Any,
    X: np.ndarray,
    reference: str | np.ndarray | None = "zero",
    *,
    method: ExplainMethod = "ig",
    space: AttrSpace = "output",
    output: Literal["auto", "margin", "probability"] = "auto",
    backend: BackendName = "auto",
    batch_size: int = 512,
) -> np.ndarray:
    """Compute exact closed-form feature attributions for any kernel SVM / SVR / KRR / GP.

    Parameters
    ----------
    model : KernelModel | sklearn/cuML estimator | Pipeline | HarpeSVR
        Fitted kernel machine (auto-converted via :func:`~kernelexplain.adapters.to_kernel_model`).
    X : array-like of shape ``(N, D)`` or ``(D,)``
        Input samples in raw feature space.
    reference : "zero" | "mean" | ndarray
        Baseline(s) in raw feature space (``(D,)``, ``(K, D)`` shared, or ``(N, K, D)`` per-query).
    method : {"ig", "deeplift", "shapley"}
        - ``"ig"`` (default): exact analytical input-space Integrated Gradients.
        - ``"deeplift"``: exact single-step distance-space DeepLIFT secant multiplier.
        - ``"shapley"``: exact polynomial-time interventional Shapley values (supported for
          ``linear``, ``poly``, ``rbf``, and ``laplacian`` kernels, including ARD weights).
    space : {"output", "linear"}
        ``"output"`` propagates attributions through ``output_link`` (e.g. Platt sigmoid,
        ``expm1``) so completeness holds in output space; ``"linear"`` returns raw margin
        attributions.
    output : {"auto", "margin", "probability"}
        Passed to :func:`~kernelexplain.adapters.from_sklearn`.
    backend : {"auto", "cpu", "cupy"}
        Execution backend. ``"auto"`` uses CuPy GPU when available and the workload is
        large enough, otherwise parallel Numba + BLAS on CPU.
    batch_size : int
        Number of ``(query, ref)`` pairs processed per batched GEMM chunk.
    """
    if method not in ("ig", "deeplift", "shapley"):
        raise ValueError(f"method must be 'ig', 'deeplift', or 'shapley', got {method!r}.")
    if space not in ("output", "linear"):
        raise ValueError(f"space must be 'output' or 'linear', got {space!r}.")
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}.")

    km = to_kernel_model(model, output=output)
    if method == "shapley" and km.kernel.kind not in ("linear", "poly", "rbf", "laplacian"):
        raise ValueError(
            "Exact polynomial-time interventional Shapley (method='shapley') is supported for "
            f"factorizing/polynomial kernels ('linear', 'poly', 'rbf', 'laplacian'); got "
            f"kernel={km.kernel.kind!r}. Use method='ig' or method='deeplift' for this kernel."
        )
    x_raw = np.asarray(X, dtype=np.float64)
    was_1d = x_raw.ndim == 1
    if was_1d:
        x_raw = x_raw[None, :]
    if x_raw.ndim != 2 or x_raw.shape[1] != km.n_features:
        raise ValueError(f"Expected X with {km.n_features} features, got shape {x_raw.shape}.")

    n_q = x_raw.shape[0]
    ref_3d = _normalize_references(reference, x_raw, km)
    n_ref = ref_3d.shape[1]
    n_pairs = n_q * n_ref

    resolved = resolve_backend(backend, work_size=n_pairs * km.n_support * km.n_features)
    xp = get_xp(resolved)

    z_x_all = km.transform_inputs(x_raw)
    z_r_flat = km.transform_inputs(ref_3d.reshape(n_pairs, km.n_features))
    z_x_flat = np.repeat(z_x_all, n_ref, axis=0)

    sv_xp = xp.asarray(km.support_vectors, dtype=xp.float64)
    dc_xp = xp.asarray(km.dual_coef, dtype=xp.float64)
    intercept_xp = xp.asarray(km.intercept, dtype=xp.float64)
    w_xp = (
        xp.asarray(km.kernel.feature_weights, dtype=xp.float64)
        if km.kernel.feature_weights is not None
        else None
    )

    sv_w2_xp = None
    if km.kernel.kind in ("rbf", "rational_quadratic", "matern"):
        sv_w = sv_xp if w_xp is None else (sv_xp * w_xp[None, :])
        sv_w2_xp = xp.sum(sv_xp * sv_w, axis=1)

    pair_out = np.empty((n_pairs, km.n_outputs, km.n_features), dtype=np.float64)
    apply_link = space == "output" and km.output_link.kind != "identity"

    for start in range(0, n_pairs, batch_size):
        end = min(start + batch_size, n_pairs)
        zx_b = xp.asarray(z_x_flat[start:end], dtype=xp.float64)
        zr_b = xp.asarray(z_r_flat[start:end], dtype=xp.float64)

        a_b, fx_b, fr_b = _explain_batch_linear_xp(
            km,
            zx_b,
            zr_b,
            sv_xp,
            dc_xp,
            intercept_xp,
            w_xp,
            sv_w2_xp,
            method,
            resolved,
            xp,
        )
        a_host = to_host(a_b)
        if apply_link:
            scale = km.output_link.rescale_multiplier(to_host(fx_b), to_host(fr_b))  # (B, C)
            a_host = a_host * scale[:, :, None]
        pair_out[start:end] = a_host

    out = pair_out.reshape(n_q, n_ref, km.n_outputs, km.n_features).mean(axis=1)
    if km.squeeze_output and km.n_outputs == 1:
        out = out[:, 0, :]
        return out[0] if was_1d else out
    return out[0] if was_1d else out
