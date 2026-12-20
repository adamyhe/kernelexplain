"""Exact closed-form Integrated Gradients and DeepLIFT attribution for kernel machines.

Vectorized into batched BLAS GEMMs across queries/references with parallel Numba CPU
kernels and optional fused CuPy CUDA GPU kernels.
"""

from __future__ import annotations

import math
from contextlib import nullcontext
from typing import Any, Literal

import numpy as np

from kernelexplain.adapters import to_kernel_model
from kernelexplain.backends import (
    BackendName,
    DTypeName,
    ResolvedBackend,
    get_xp,
    resolve_backend,
    resolve_dtype,
    to_host,
)
from kernelexplain.backends.numba import (
    laplacian_deeplift_batch_numba,
    laplacian_grad_accum_numba,
    laplacian_ig_batch_numba,
    laplacian_kernel_at_points_numba,
    poly_shapley_batch_numba,
    product_shapley_batch_numba,
    radial_gl_weights_numba,
    rbf_ig_weights_numba,
)
from kernelexplain.ir import KernelEnsemble, KernelModel, KernelSpec

ExplainMethod = Literal["ig", "deeplift", "shapley"]
AttrSpace = Literal["output", "linear", "output_rescale"]

# Precomputed 4-point and 32-point Gauss-Legendre nodes/weights on [0, 1]
_GL4_X, _GL4_W = np.polynomial.legendre.leggauss(4)
_GL4_T = np.ascontiguousarray(0.5 * (_GL4_X + 1.0), dtype=np.float64)
_GL4_WT = np.ascontiguousarray(0.5 * _GL4_W, dtype=np.float64)

_GL_X, _GL_W = np.polynomial.legendre.leggauss(32)
_GL_T = np.ascontiguousarray(0.5 * (_GL_X + 1.0), dtype=np.float64)
_GL_WT = np.ascontiguousarray(0.5 * _GL_W, dtype=np.float64)

_SHAPLEY_GL_CACHE: dict[int, tuple[np.ndarray, np.ndarray]] = {}
_POLY_SHAPLEY_CACHE: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
_COMP_GL_CACHE: dict[int, tuple[np.ndarray, np.ndarray]] = {}


def _composite_gl_grid(n_sub: int) -> tuple[np.ndarray, np.ndarray]:
    """Return cached composite 32-pt Gauss-Legendre nodes/weights on ``[0, 1]``."""
    cached = _COMP_GL_CACHE.get(n_sub)
    if cached is not None:
        return cached
    edges = np.linspace(0.0, 1.0, n_sub + 1, dtype=np.float64)
    h = 1.0 / float(n_sub)
    ts = np.concatenate([edges[k] + h * _GL_T for k in range(n_sub)])
    ws = np.concatenate([h * _GL_WT for _ in range(n_sub)])
    cached = (np.ascontiguousarray(ts), np.ascontiguousarray(ws))
    _COMP_GL_CACHE[n_sub] = cached
    return cached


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
    """Return ``(K(u), dK/du)`` on array module ``xp`` (NumPy or CuPy) preserving ``u.dtype``."""
    dt = u.dtype
    if spec.kind == "linear":
        return dt.type(spec.scale) * u, xp.full_like(u, spec.scale, dtype=dt)
    if spec.kind == "poly":
        lin = dt.type(spec.gamma) * u + dt.type(spec.coef0)
        val = dt.type(spec.scale) * xp.power(lin, spec.degree)
        if spec.degree == 0:
            der = xp.zeros_like(u, dtype=dt)
        else:
            der = dt.type(spec.scale * spec.degree * spec.gamma) * xp.power(lin, spec.degree - 1)
        return val, der
    if spec.kind == "sigmoid":
        th = xp.tanh(dt.type(spec.gamma) * u + dt.type(spec.coef0))
        return dt.type(spec.scale) * th, dt.type(spec.scale * spec.gamma) * (dt.type(1.0) - th * th)
    if spec.kind in ("rbf", "laplacian"):
        ex = xp.exp(dt.type(-spec.gamma) * u)
        return dt.type(spec.scale) * ex, dt.type(-spec.scale * spec.gamma) * ex
    if spec.kind == "rational_quadratic":
        denom = dt.type(2.0 * spec.alpha * (spec.length_scale**2))
        base = dt.type(1.0) + u / denom
        val = dt.type(spec.scale) * xp.power(base, dt.type(-spec.alpha))
        der = dt.type(-spec.scale * (spec.alpha / (2.0 * spec.alpha * (spec.length_scale**2)))) * xp.power(
            base, dt.type(-spec.alpha - 1.0)
        )
        return val, der
    if spec.kind == "matern":
        ell2 = spec.length_scale**2
        r = xp.sqrt(xp.maximum(u, dt.type(0.0))) / dt.type(spec.length_scale)
        if spec.nu == 0.5:
            ex = xp.exp(-r)
            val = dt.type(spec.scale) * ex
            safe_r = xp.where(r > dt.type(1e-12), r, dt.type(1.0))
            der = xp.where(
                r > dt.type(1e-12), dt.type(-spec.scale / (2.0 * ell2)) * ex / safe_r, dt.type(0.0)
            )
            return val, der
        if spec.nu == 1.5:
            s3 = dt.type(np.sqrt(3.0)) * r
            ex = xp.exp(-s3)
            val = dt.type(spec.scale) * (dt.type(1.0) + s3) * ex
            der = dt.type(-spec.scale * (1.5 / ell2)) * ex
            return val, der
        s5 = dt.type(np.sqrt(5.0)) * r
        ex = xp.exp(-s5)
        val = dt.type(spec.scale) * (dt.type(1.0) + s5 + dt.type(5.0 / 3.0) * r * r) * ex
        der = dt.type(-spec.scale * (5.0 / (6.0 * ell2))) * (dt.type(1.0) + s5) * ex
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
    *,
    sv_slice: slice = slice(None),
    include_intercept: bool = True,
) -> tuple[Any, Any, Any]:
    """Compute linear-space attributions for a batch ``(B, D)`` on ``xp``.

    Supports full ``float64`` and mixed ``float32``/``float64`` precision (``sv, z_x, z_r``
    in ``float32`` for GEMMs with ``float64`` kernel/output accumulation), and exact
    additive SV-chunking via ``sv_slice`` / ``include_intercept``.
    Returns ``(attr[B, C, D], f_x[B, C], f_r[B, C])`` on ``xp`` in ``float64``.
    """
    spec = km.kernel
    n_b, n_feat = z_x.shape
    n_out = dc.shape[0]
    sv_host = km.support_vectors[sv_slice]
    dc_host = km.dual_coef[:, sv_slice]
    b_host = km.intercept if include_intercept else np.zeros_like(km.intercept)
    use_f32 = sv.dtype == xp.float32
    gemm_dt = xp.float32 if use_f32 else xp.float64
    delta = z_x - z_r  # (B, D) in gemm_dt
    delta64 = delta.astype(xp.float64) if use_f32 else delta

    # 1. Dot-product kernels
    if spec.kind in ("linear", "poly", "sigmoid"):
        if method == "shapley" and spec.kind == "poly" and spec.degree >= 3:
            if spec.degree == 3:
                # Exact 4-GEMM closed-form cubic polynomial interventional Shapley
                u_x = (z_x @ sv.T).astype(xp.float64) if use_f32 else (z_x @ sv.T)
                u_r = (z_r @ sv.T).astype(xp.float64) if use_f32 else (z_r @ sv.T)
                zx_lin = spec.gamma * u_x + spec.coef0
                zr_lin = spec.gamma * u_r + spec.coef0
                k_x = spec.scale * (zx_lin * zx_lin * zx_lin)
                k_r = spec.scale * (zr_lin * zr_lin * zr_lin)
                f_x = k_x @ dc.T + intercept[None, :]
                f_r = k_r @ dc.T + intercept[None, :]
                g_delta = gemm_dt(spec.gamma) * delta
                g_delta2 = g_delta * g_delta
                s1 = (g_delta @ sv.T).astype(xp.float64) if use_f32 else (g_delta @ sv.T)
                sv2 = sv * sv
                s2 = (g_delta2 @ sv2.T).astype(xp.float64) if use_f32 else (g_delta2 @ sv2.T)
                w_lin = spec.scale * (3.0 * zr_lin * zr_lin + 3.0 * zr_lin * s1 + s1 * s1 + 0.5 * s2)
                w_quad = (-0.5 * spec.scale) * s1
                g_d64 = spec.gamma * delta64
                g_d2_64 = g_d64 * g_d64
                attr = xp.empty((n_b, n_out, n_feat), dtype=xp.float64)
                for c in range(n_out):
                    dc_c = dc[c][None, :]
                    wl_dc = (w_lin * dc_c).astype(gemm_dt) if use_f32 else (w_lin * dc_c)
                    wq_dc = (w_quad * dc_c).astype(gemm_dt) if use_f32 else (w_quad * dc_c)
                    p1 = (wl_dc @ sv).astype(xp.float64) if use_f32 else (wl_dc @ sv)
                    p2 = (wq_dc @ sv2).astype(xp.float64) if use_f32 else (wq_dc @ sv2)
                    attr[:, c, :] = p1 * g_d64 + p2 * g_d2_64
                return attr, f_x, f_r

            gl_t, gl_wt, c_bern, binom = _get_poly_shapley_tables(spec.degree)
            a_cpu, fx_cpu, fr_cpu = poly_shapley_batch_numba(
                spec.gamma,
                spec.coef0,
                spec.degree,
                spec.scale,
                np.ascontiguousarray(sv_host),
                np.ascontiguousarray(dc_host),
                b_host,
                np.ascontiguousarray(to_host(z_x), dtype=np.float64),
                np.ascontiguousarray(to_host(z_r), dtype=np.float64),
                gl_t,
                gl_wt,
                c_bern,
                binom,
            )
            return a_cpu, fx_cpu, fr_cpu

        # Exact IG == exact DeepLIFT (and exact Shapley for linear & poly degree <= 2)
        u_x = (z_x @ sv.T).astype(xp.float64) if use_f32 else (z_x @ sv.T)
        u_r = (z_r @ sv.T).astype(xp.float64) if use_f32 else (z_r @ sv.T)
        k_x, _ = _kernel_g_and_deriv_xp(spec, u_x, xp)
        k_r, _ = _kernel_g_and_deriv_xp(spec, u_r, xp)
        f_x = k_x @ dc.T + intercept[None, :]  # (B, C)
        f_r = k_r @ dc.T + intercept[None, :]  # (B, C)
        mult = _secant_multiplier_xp(spec, u_x, u_r, xp)  # (B, n_sv) in float64

        attr = xp.empty((n_b, n_out, n_feat), dtype=xp.float64)
        for c in range(n_out):
            m_dc = (mult * dc[c][None, :]).astype(gemm_dt) if use_f32 else (mult * dc[c][None, :])
            back = (m_dc @ sv).astype(xp.float64) if use_f32 else (m_dc @ sv)
            attr[:, c, :] = back * delta64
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
            np.ascontiguousarray(sv_host),
            np.ascontiguousarray(dc_host),
            b_host,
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
                np.ascontiguousarray(sv_host),
                np.ascontiguousarray(dc_host),
                b_host,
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
            np.ascontiguousarray(sv_host),
            np.ascontiguousarray(dc_host),
            b_host,
            w_host,
            np.ascontiguousarray(z_x, dtype=np.float64),
            np.ascontiguousarray(z_r, dtype=np.float64),
        )

    # 4. Weighted squared-Euclidean radial kernels: RBF, Rational Quadratic, Matérn
    assert sv_w2 is not None
    w_g = w_vec.astype(gemm_dt) if (use_f32 and w_vec is not None) else w_vec
    w_delta = delta if w_g is None else (delta * w_g[None, :])
    z_x_w = z_x if w_g is None else (z_x * w_g[None, :])
    z_r_w = z_r if w_g is None else (z_r * w_g[None, :])

    z_x64 = z_x.astype(xp.float64) if use_f32 else z_x
    z_r64 = z_r.astype(xp.float64) if use_f32 else z_r
    w_delta64 = delta64 if w_vec is None else (delta64 * w_vec[None, :])
    z_x_w64 = z_x64 if w_vec is None else (z_x64 * w_vec[None, :])
    z_r_w64 = z_r64 if w_vec is None else (z_r64 * w_vec[None, :])

    a_vec64 = xp.sum(delta64 * w_delta64, axis=1)  # (B,) float64
    x_norm2 = xp.sum(z_x64 * z_x_w64, axis=1)  # (B,) float64
    r_norm2 = xp.sum(z_r64 * z_r_w64, axis=1)  # (B,) float64

    dot_r = z_r_w @ sv.T  # (B, n_sv) in gemm_dt
    dot_x = z_x_w @ sv.T  # (B, n_sv) in gemm_dt
    if use_f32:
        c_mat = xp.maximum(
            r_norm2.astype(xp.float32)[:, None]
            + sv_w2.astype(xp.float32)[None, :]
            - xp.float32(2.0) * dot_r,
            xp.float32(0.0),
        )
        dx2_mat = xp.maximum(
            x_norm2.astype(xp.float32)[:, None]
            + sv_w2.astype(xp.float32)[None, :]
            - xp.float32(2.0) * dot_x,
            xp.float32(0.0),
        )
    else:
        c_mat = xp.maximum(r_norm2[:, None] + sv_w2[None, :] - 2.0 * dot_r, 0.0)
        dx2_mat = xp.maximum(x_norm2[:, None] + sv_w2[None, :] - 2.0 * dot_x, 0.0)

    k_x, _ = _kernel_g_and_deriv_xp(spec, dx2_mat, xp)
    k_r, _ = _kernel_g_and_deriv_xp(spec, c_mat, xp)
    k_x64 = k_x.astype(xp.float64) if use_f32 else k_x
    k_r64 = k_r.astype(xp.float64) if use_f32 else k_r
    f_x = k_x64 @ dc.T + intercept[None, :]
    f_r = k_r64 @ dc.T + intercept[None, :]

    active = (a_vec64 > 1e-24)[:, None]  # (B, 1)

    if method == "deeplift":
        mult = _secant_multiplier_xp(
            spec,
            dx2_mat.astype(xp.float64) if use_f32 else dx2_mat,
            c_mat.astype(xp.float64) if use_f32 else c_mat,
            xp,
        )  # (B, n_sv) float64
        xr_sum = z_x64 + z_r64  # (B, D) float64
        attr = xp.empty((n_b, n_out, n_feat), dtype=xp.float64)
        for c in range(n_out):
            dm = mult * dc[c][None, :]  # (B, n_sv) float64
            sum_dm = xp.sum(dm, axis=1, keepdims=True)  # (B, 1) float64
            dm_g = dm.astype(gemm_dt) if use_f32 else dm
            dm_sv = (dm_g @ sv).astype(xp.float64) if use_f32 else (dm_g @ sv)
            raw = (xr_sum * sum_dm - 2.0 * dm_sv) * w_delta64
            attr[:, c, :] = xp.where(active, raw, 0.0)
        return attr, f_x, f_r

    # method == "ig": exact cancellation-free B_mat via one GEMM (w_delta @ sv.T)
    dot_d = w_delta @ sv.T  # (B, n_sv) in gemm_dt
    zr_wd = xp.sum(z_r64 * w_delta64, axis=1)
    if use_f32:
        b_mat = xp.float32(2.0) * (zr_wd.astype(xp.float32)[:, None] - dot_d)
        a_arg = a_vec64.astype(xp.float32)
    else:
        b_mat = 2.0 * (zr_wd[:, None] - dot_d)
        a_arg = a_vec64

    if spec.kind == "rbf":
        if resolved == "cupy":
            from kernelexplain.backends.cupy import rbf_ig_weights_cupy

            w0, w1_dc = rbf_ig_weights_cupy(
                spec.gamma, spec.scale, a_arg, b_mat, c_mat, k_r, k_x, dc
            )
        else:
            w0, w1_dc = rbf_ig_weights_numba(
                spec.gamma, spec.scale, a_arg, b_mat, c_mat, k_r, k_x, dc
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
                a_arg,
                b_mat,
                c_mat,
                k_r,
                k_x,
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
                a_arg,
                b_mat,
                c_mat,
                k_r,
                k_x,
                dc,
                _GL_T,
                _GL_WT,
            )

    attr = xp.empty((n_b, n_out, n_feat), dtype=xp.float64)
    for c in range(n_out):
        if use_f32:
            dc_w0 = w0 * dc[c].astype(xp.float32)[None, :]  # (B, n_sv) float32
            term_r = xp.sum(dc_w0.astype(xp.float64), axis=1, keepdims=True) * z_r64
            term_sv = (dc_w0 @ sv).astype(xp.float64)  # float32 sgemm -> float64
        else:
            dc_w0 = w0 * dc[c][None, :]
            term_r = xp.sum(dc_w0, axis=1, keepdims=True) * z_r64
            term_sv = dc_w0 @ sv
        term_d = w1_dc[:, c : c + 1] * delta64
        raw = (term_r - term_sv + term_d) * w_delta64
        attr[:, c, :] = xp.where(active, raw, 0.0)
    return attr, f_x, f_r


def _explain_batch_linear_chunked_xp(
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
    sv_chunk: int,
) -> tuple[Any, Any, Any]:
    """Evaluate ``_explain_batch_linear_xp`` with exact additive chunking over support vectors."""
    n_sv = km.n_support
    if sv_chunk >= n_sv:
        return _explain_batch_linear_xp(
            km, z_x, z_r, sv, dc, intercept, w_vec, sv_w2, method, resolved, xp
        )
    n_b, n_feat = z_x.shape
    n_out = dc.shape[0]
    attr_acc = xp.zeros((n_b, n_out, n_feat), dtype=xp.float64)
    fx_acc = xp.broadcast_to(intercept[None, :], (n_b, n_out)).copy()
    fr_acc = xp.broadcast_to(intercept[None, :], (n_b, n_out)).copy()
    zero_b = xp.zeros((n_out,), dtype=xp.float64)
    for s0 in range(0, n_sv, sv_chunk):
        s1 = min(s0 + sv_chunk, n_sv)
        sl = slice(s0, s1)
        a_c, fx_c, fr_c = _explain_batch_linear_xp(
            km,
            z_x,
            z_r,
            sv[sl],
            dc[:, sl],
            zero_b,
            w_vec,
            None if sv_w2 is None else sv_w2[sl],
            method,
            resolved,
            xp,
            sv_slice=sl,
            include_intercept=False,
        )
        attr_acc += xp.asarray(a_c, dtype=xp.float64)
        fx_acc += xp.asarray(fx_c, dtype=xp.float64)
        fr_acc += xp.asarray(fr_c, dtype=xp.float64)
    return attr_acc, fx_acc, fr_acc


def _explain_batch_ig_nonlinear_link_xp(
    km: KernelModel,
    z_x: Any,
    z_r: Any,
    sv: Any,
    dc: Any,
    w_vec: Any | None,
    sv_w2: Any | None,
    xp: Any,
    sv_chunk: int | None = None,
) -> np.ndarray:
    """Compute true output-space IG ``(B, C, D)`` through a nonlinear (or coupled) OutputLink.

    Exploits the 1D path parameterization ``u_i(t)`` so quadrature runs purely in scalar
    ``(B, n_sv)`` space with adaptive completeness-verified refinement, followed by a single
    ``(B, n_sv) @ (n_sv, D)`` GEMM per output class (dot-product and radial kernels) or
    zero-3D-tensor Numba accumulation (Laplacian).
    """
    spec = km.kernel
    link = km.output_link
    coupled = link.is_coupled
    n_b, n_feat = z_x.shape
    n_out, n_sv = dc.shape
    eff_sv_chunk = n_sv if (sv_chunk is None or sv_chunk >= n_sv) else sv_chunk
    use_f32 = sv.dtype == xp.float32
    gemm_dt = xp.float32 if use_f32 else xp.float64
    delta = z_x - z_r
    delta64 = delta.astype(xp.float64) if use_f32 else delta
    rel_tol = 1e-4 if use_f32 else 1e-10

    # 1. Dot-product kernels: u_i(t) = u_r + t * du
    if spec.kind in ("linear", "poly", "sigmoid"):
        if eff_sv_chunk < n_sv:
            f_x = np.broadcast_to(km.intercept[None, :], (n_b, n_out)).copy()
            f_r = np.broadcast_to(km.intercept[None, :], (n_b, n_out)).copy()
            for s0 in range(0, n_sv, eff_sv_chunk):
                s1 = min(s0 + eff_sv_chunk, n_sv)
                sv_c, dc_c = sv[s0:s1], dc[:, s0:s1]
                ux_c = (z_x @ sv_c.T).astype(xp.float64) if use_f32 else (z_x @ sv_c.T)
                ur_c = (z_r @ sv_c.T).astype(xp.float64) if use_f32 else (z_r @ sv_c.T)
                kx_c, _ = _kernel_g_and_deriv_xp(spec, ux_c, xp)
                kr_c, _ = _kernel_g_and_deriv_xp(spec, ur_c, xp)
                f_x += to_host(kx_c @ dc_c.T)
                f_r += to_host(kr_c @ dc_c.T)
            y_diff = link.apply(f_x) - link.apply(f_r)

            attr_out = np.zeros((n_b, n_out, n_feat), dtype=np.float64)
            rem = np.where(np.max(np.abs(to_host(delta64)), axis=1) > 1e-15)[0]
            for n_sub in (1, 2, 4, 8, 16, 32):
                if rem.size == 0:
                    break
                rem_xp = xp.asarray(rem)
                zx_s, zr_s, d64_s = z_x[rem_xp], z_r[rem_xp], delta64[rem_xp]
                t_grid, wt_grid = _composite_gl_grid(n_sub)
                n_q = t_grid.shape[0]
                f_grid = np.broadcast_to(km.intercept[None, None, :], (rem.size, n_q, n_out)).copy()
                for s0 in range(0, n_sv, eff_sv_chunk):
                    s1 = min(s0 + eff_sv_chunk, n_sv)
                    sv_c, dc_c = sv[s0:s1], dc[:, s0:s1]
                    ur_c = (zr_s @ sv_c.T).astype(xp.float64) if use_f32 else (zr_s @ sv_c.T)
                    ux_c = (zx_s @ sv_c.T).astype(xp.float64) if use_f32 else (zx_s @ sv_c.T)
                    du_c = ux_c - ur_c
                    for q_idx, t_q in enumerate(t_grid):
                        k_t, _ = _kernel_g_and_deriv_xp(spec, ur_c + float(t_q) * du_c, xp)
                        f_grid[:, q_idx, :] += to_host(k_t @ dc_c.T)
                flat_f = f_grid.reshape(rem.size * n_q, n_out)
                if coupled:
                    j_grid = link.jacobian(flat_f).reshape(rem.size, n_q, n_out, n_out)
                else:
                    d_grid = link.derivative(flat_f).reshape(rem.size, n_q, n_out)

                attr_s = xp.zeros((rem.size, n_out, n_feat), dtype=xp.float64)
                est_s = np.zeros((rem.size, n_out), dtype=np.float64)
                for s0 in range(0, n_sv, eff_sv_chunk):
                    s1 = min(s0 + eff_sv_chunk, n_sv)
                    sv_c, dc_c = sv[s0:s1], dc[:, s0:s1]
                    ur_c = (zr_s @ sv_c.T).astype(xp.float64) if use_f32 else (zr_s @ sv_c.T)
                    ux_c = (zx_s @ sv_c.T).astype(xp.float64) if use_f32 else (zx_s @ sv_c.T)
                    du_c = ux_c - ur_c
                    w0_c = xp.zeros((rem.size, n_out, s1 - s0), dtype=xp.float64)
                    for q_idx, (t_q, wt_q) in enumerate(zip(t_grid, wt_grid)):
                        _, dk_t = _kernel_g_and_deriv_xp(spec, ur_c + float(t_q) * du_c, xp)
                        if coupled:
                            jac = xp.asarray(j_grid[:, q_idx], dtype=xp.float64)
                            w0_c += (float(wt_q) * dk_t[:, None, :]) * xp.matmul(jac, dc_c)
                        else:
                            der = xp.asarray(d_grid[:, q_idx], dtype=xp.float64)
                            w0_c += (float(wt_q) * der[:, :, None]) * (
                                dk_t[:, None, :] * dc_c[None, :, :]
                            )
                    est_s += to_host(xp.sum(w0_c * du_c[:, None, :], axis=2))
                    for c in range(n_out):
                        wc = w0_c[:, c, :].astype(gemm_dt) if use_f32 else w0_c[:, c, :]
                        back = (wc @ sv_c).astype(xp.float64) if use_f32 else (wc @ sv_c)
                        attr_s[:, c, :] += back * d64_s
                attr_out[rem] = to_host(attr_s)
                err = np.max(np.abs(est_s - y_diff[rem]), axis=1)
                tol = rel_tol * (1.0 + np.max(np.abs(y_diff[rem]), axis=1))
                rem = rem[err > tol]
            return attr_out

        u_r = (z_r @ sv.T).astype(xp.float64) if use_f32 else (z_r @ sv.T)
        u_x = (z_x @ sv.T).astype(xp.float64) if use_f32 else (z_x @ sv.T)
        du = u_x - u_r
        k_x, _ = _kernel_g_and_deriv_xp(spec, u_x, xp)
        k_r, _ = _kernel_g_and_deriv_xp(spec, u_r, xp)
        f_x = to_host(k_x @ dc.T) + km.intercept[None, :]
        f_r = to_host(k_r @ dc.T) + km.intercept[None, :]
        y_diff = link.apply(f_x) - link.apply(f_r)

        w0 = xp.zeros((n_b, n_out, n_sv), dtype=xp.float64)
        rem = np.where(np.max(np.abs(to_host(delta64)), axis=1) > 1e-15)[0]

        for n_sub in (1, 2, 4, 8, 16, 32):
            if rem.size == 0:
                break
            rem_xp = xp.asarray(rem)
            ur_s = u_r[rem_xp]
            du_s = du[rem_xp]
            w0_s = xp.zeros((rem.size, n_out, n_sv), dtype=xp.float64)
            t_grid, wt_grid = _composite_gl_grid(n_sub)
            for t_q, wt_q in zip(t_grid, wt_grid):
                u_t = ur_s + float(t_q) * du_s
                k_t, dk_t = _kernel_g_and_deriv_xp(spec, u_t, xp)
                f_t = to_host(k_t @ dc.T) + km.intercept[None, :]
                if coupled:
                    jac = xp.asarray(link.jacobian(f_t), dtype=xp.float64)
                    j_dc = xp.matmul(jac, dc)
                    w0_s += (float(wt_q) * dk_t[:, None, :]) * j_dc
                else:
                    der = xp.asarray(link.derivative(f_t), dtype=xp.float64)
                    w0_s += (float(wt_q) * der[:, :, None]) * (dk_t[:, None, :] * dc[None, :, :])
            w0[rem_xp] = w0_s
            est = to_host(xp.sum(w0_s * du_s[:, None, :], axis=2))
            err = np.max(np.abs(est - y_diff[rem]), axis=1)
            tol = rel_tol * (1.0 + np.max(np.abs(y_diff[rem]), axis=1))
            rem = rem[err > tol]

        attr = xp.empty((n_b, n_out, n_feat), dtype=xp.float64)
        for c in range(n_out):
            w0_c = w0[:, c, :].astype(gemm_dt) if use_f32 else w0[:, c, :]
            back = (w0_c @ sv).astype(xp.float64) if use_f32 else (w0_c @ sv)
            attr[:, c, :] = back * delta64
        return to_host(attr)

    # 2. Laplacian kernel: exact knot-partitioned GL when knot count is moderate,
    #    falling back to zero-3D-tensor adaptive composite GL for very large n_sv * D
    if spec.kind == "laplacian":
        w_host = (
            np.ones(n_feat, dtype=np.float64)
            if spec.feature_weights is None
            else spec.feature_weights
        )
        zx_h = np.ascontiguousarray(to_host(z_x), dtype=np.float64)
        zr_h = np.ascontiguousarray(to_host(z_r), dtype=np.float64)
        delta_h = zx_h - zr_h
        k_x_h = laplacian_kernel_at_points_numba(
            spec.gamma, spec.scale, km.support_vectors, w_host, zx_h
        )
        k_r_h = laplacian_kernel_at_points_numba(
            spec.gamma, spec.scale, km.support_vectors, w_host, zr_h
        )
        f_x = k_x_h @ km.dual_coef.T + km.intercept[None, :]
        f_r = k_r_h @ km.dual_coef.T + km.intercept[None, :]
        y_diff = link.apply(f_x) - link.apply(f_r)

        attr_h = np.zeros((n_b, n_out, n_feat), dtype=np.float64)
        rem_fallback: list[int] = []

        for b in range(n_b):
            db = delta_h[b]
            nz = np.abs(db) > 1e-15
            if not np.any(nz):
                continue
            if n_sv * int(np.sum(nz)) <= 2048:
                ts = (km.support_vectors[:, nz] - zr_h[b, nz][None, :]) / db[nz][None, :]
                valid = ts[(ts > 0.0) & (ts < 1.0)]
                knots = np.concatenate([[0.0], np.unique(valid), [1.0]])
                dt = np.diff(knots)
                keep = dt > 1e-15
                if not np.any(keep):
                    continue
                t0s = knots[:-1][keep]
                dts = dt[keep]
                t_pts = (t0s[:, None] + dts[:, None] * _GL4_T[None, :]).ravel()
                w_pts = (dts[:, None] * _GL4_WT[None, :]).ravel()
                z_pts = np.ascontiguousarray(zr_h[b][None, :] + t_pts[:, None] * db[None, :])
                k_pts = laplacian_kernel_at_points_numba(
                    spec.gamma, spec.scale, km.support_vectors, w_host, z_pts
                )
                f_pts = k_pts @ km.dual_coef.T + km.intercept[None, :]
                if coupled:
                    j_dc = np.matmul(link.jacobian(f_pts), km.dual_coef)
                    sv_w = (w_pts[:, None, None] * k_pts[:, None, :]) * j_dc
                else:
                    der = link.derivative(f_pts)
                    sv_w = (w_pts[:, None, None] * der[:, :, None]) * (
                        k_pts[:, None, :] * km.dual_coef[None, :, :]
                    )
                delta_rep = np.broadcast_to(db[None, :], z_pts.shape).copy()
                attr_pts = np.zeros((t_pts.shape[0], n_out, n_feat), dtype=np.float64)
                laplacian_grad_accum_numba(
                    spec.gamma,
                    km.support_vectors,
                    w_host,
                    z_pts,
                    delta_rep,
                    np.ascontiguousarray(sv_w),
                    attr_pts,
                )
                attr_h[b] = np.sum(attr_pts, axis=0)
                est_b = np.sum(attr_h[b], axis=1)
                if np.max(np.abs(est_b - y_diff[b])) > 1e-10 * (1.0 + np.max(np.abs(y_diff[b]))):
                    rem_fallback.append(b)
            else:
                rem_fallback.append(b)

        rem = np.asarray(rem_fallback, dtype=np.int64)
        for n_sub in (1, 2, 4, 8, 16, 32):
            if rem.size == 0:
                break
            zr_s = np.ascontiguousarray(zr_h[rem])
            delta_s = np.ascontiguousarray(delta_h[rem])
            attr_s = np.zeros((rem.size, n_out, n_feat), dtype=np.float64)
            t_grid, wt_grid = _composite_gl_grid(n_sub)
            for t_q, wt_q in zip(t_grid, wt_grid):
                z_t = np.ascontiguousarray(zr_s + float(t_q) * delta_s)
                k_t = laplacian_kernel_at_points_numba(
                    spec.gamma, spec.scale, km.support_vectors, w_host, z_t
                )
                f_t = k_t @ km.dual_coef.T + km.intercept[None, :]
                if coupled:
                    j_dc = np.matmul(link.jacobian(f_t), km.dual_coef)
                    sv_w = (float(wt_q) * k_t[:, None, :]) * j_dc
                else:
                    der = link.derivative(f_t)
                    sv_w = (float(wt_q) * der[:, :, None]) * (
                        k_t[:, None, :] * km.dual_coef[None, :, :]
                    )
                laplacian_grad_accum_numba(
                    spec.gamma,
                    km.support_vectors,
                    w_host,
                    z_t,
                    delta_s,
                    np.ascontiguousarray(sv_w),
                    attr_s,
                )
            attr_h[rem] = attr_s
            est = np.sum(attr_s, axis=2)
            err = np.max(np.abs(est - y_diff[rem]), axis=1)
            tol = 1e-8 * (1.0 + np.max(np.abs(y_diff[rem]), axis=1))
            rem = rem[err > tol]
        return attr_h

    # 3. Radial kernels (RBF, Rational Quadratic, Matérn): u_i(t) = a t^2 + b_i t + c_i
    assert sv_w2 is not None
    w_g = w_vec.astype(gemm_dt) if (use_f32 and w_vec is not None) else w_vec
    w_delta = delta if w_g is None else (delta * w_g[None, :])
    z_x_w = z_x if w_g is None else (z_x * w_g[None, :])
    z_r_w = z_r if w_g is None else (z_r * w_g[None, :])

    z_x64 = z_x.astype(xp.float64) if use_f32 else z_x
    z_r64 = z_r.astype(xp.float64) if use_f32 else z_r
    w_delta64 = delta64 if w_vec is None else (delta64 * w_vec[None, :])
    z_x_w64 = z_x64 if w_vec is None else (z_x64 * w_vec[None, :])
    z_r_w64 = z_r64 if w_vec is None else (z_r64 * w_vec[None, :])

    a_vec = xp.sum(delta64 * w_delta64, axis=1)
    x_norm2 = xp.sum(z_x64 * z_x_w64, axis=1)
    r_norm2 = xp.sum(z_r64 * z_r_w64, axis=1)
    zr_wd = xp.sum(z_r64 * w_delta64, axis=1)

    if eff_sv_chunk < n_sv:
        f_x = np.broadcast_to(km.intercept[None, :], (n_b, n_out)).copy()
        f_r = np.broadcast_to(km.intercept[None, :], (n_b, n_out)).copy()
        for s0 in range(0, n_sv, eff_sv_chunk):
            s1 = min(s0 + eff_sv_chunk, n_sv)
            sv_c, dc_c, w2_c = sv[s0:s1], dc[:, s0:s1], sv_w2[s0:s1]
            dr_c = (z_r_w @ sv_c.T).astype(xp.float64) if use_f32 else (z_r_w @ sv_c.T)
            dx_c = (z_x_w @ sv_c.T).astype(xp.float64) if use_f32 else (z_x_w @ sv_c.T)
            c_c = xp.maximum(r_norm2[:, None] + w2_c[None, :] - 2.0 * dr_c, 0.0)
            dx2_c = xp.maximum(x_norm2[:, None] + w2_c[None, :] - 2.0 * dx_c, 0.0)
            kx_c, _ = _kernel_g_and_deriv_xp(spec, dx2_c, xp)
            kr_c, _ = _kernel_g_and_deriv_xp(spec, c_c, xp)
            f_x += to_host(kx_c @ dc_c.T)
            f_r += to_host(kr_c @ dc_c.T)
        y_diff = link.apply(f_x) - link.apply(f_r)

        attr_out = np.zeros((n_b, n_out, n_feat), dtype=np.float64)
        rem = np.where(to_host(a_vec) > 1e-24)[0]
        for n_sub in (1, 2, 4, 8, 16, 32):
            if rem.size == 0:
                break
            rem_xp = xp.asarray(rem)
            a_s = a_vec[rem_xp]
            rn_s = r_norm2[rem_xp]
            zrw_s = z_r_w[rem_xp]
            wd_s = w_delta[rem_xp]
            zrwd_s = zr_wd[rem_xp]
            zr64_s = z_r64[rem_xp]
            d64_s = delta64[rem_xp]
            wd64_s = w_delta64[rem_xp]
            t_grid, wt_grid = _composite_gl_grid(n_sub)
            n_q = t_grid.shape[0]

            f_grid = np.broadcast_to(km.intercept[None, None, :], (rem.size, n_q, n_out)).copy()
            for s0 in range(0, n_sv, eff_sv_chunk):
                s1 = min(s0 + eff_sv_chunk, n_sv)
                sv_c, dc_c, w2_c = sv[s0:s1], dc[:, s0:s1], sv_w2[s0:s1]
                dr_c = (zrw_s @ sv_c.T).astype(xp.float64) if use_f32 else (zrw_s @ sv_c.T)
                dd_c = (wd_s @ sv_c.T).astype(xp.float64) if use_f32 else (wd_s @ sv_c.T)
                c_c = xp.maximum(rn_s[:, None] + w2_c[None, :] - 2.0 * dr_c, 0.0)
                b_c = 2.0 * (zrwd_s[:, None] - dd_c)
                for q_idx, t_q in enumerate(t_grid):
                    tf = float(t_q)
                    u_t = xp.maximum(a_s[:, None] * (tf * tf) + b_c * tf + c_c, 0.0)
                    k_t, _ = _kernel_g_and_deriv_xp(spec, u_t, xp)
                    f_grid[:, q_idx, :] += to_host(k_t @ dc_c.T)

            flat_f = f_grid.reshape(rem.size * n_q, n_out)
            if coupled:
                j_grid = link.jacobian(flat_f).reshape(rem.size, n_q, n_out, n_out)
            else:
                d_grid = link.derivative(flat_f).reshape(rem.size, n_q, n_out)

            attr_s = xp.zeros((rem.size, n_out, n_feat), dtype=xp.float64)
            est_s = np.zeros((rem.size, n_out), dtype=np.float64)
            for s0 in range(0, n_sv, eff_sv_chunk):
                s1 = min(s0 + eff_sv_chunk, n_sv)
                sv_c, dc_c, w2_c = sv[s0:s1], dc[:, s0:s1], sv_w2[s0:s1]
                dr_c = (zrw_s @ sv_c.T).astype(xp.float64) if use_f32 else (zrw_s @ sv_c.T)
                dd_c = (wd_s @ sv_c.T).astype(xp.float64) if use_f32 else (wd_s @ sv_c.T)
                c_c = xp.maximum(rn_s[:, None] + w2_c[None, :] - 2.0 * dr_c, 0.0)
                b_c = 2.0 * (zrwd_s[:, None] - dd_c)
                w0_c = xp.zeros((rem.size, n_out, s1 - s0), dtype=xp.float64)
                w1_c = xp.zeros((rem.size, n_out), dtype=xp.float64)
                for q_idx, (t_q, wt_q) in enumerate(zip(t_grid, wt_grid)):
                    tf = float(t_q)
                    tw = 2.0 * float(wt_q)
                    u_t = xp.maximum(a_s[:, None] * (tf * tf) + b_c * tf + c_c, 0.0)
                    _, dk_t = _kernel_g_and_deriv_xp(spec, u_t, xp)
                    if coupled:
                        jac = xp.asarray(j_grid[:, q_idx], dtype=xp.float64)
                        term = (tw * dk_t[:, None, :]) * xp.matmul(jac, dc_c)
                        w0_c += term
                        w1_c += tf * xp.sum(term, axis=2)
                    else:
                        der = xp.asarray(d_grid[:, q_idx], dtype=xp.float64)
                        w1_c += (tw * tf) * der * (dk_t @ dc_c.T)
                        w0_c += (tw * der[:, :, None]) * (dk_t[:, None, :] * dc_c[None, :, :])
                est_s += to_host(a_s[:, None] * w1_c + 0.5 * xp.sum(w0_c * b_c[:, None, :], axis=2))
                for c in range(n_out):
                    wc = w0_c[:, c, :]
                    term_r = xp.sum(wc, axis=1, keepdims=True) * zr64_s
                    wc_g = wc.astype(gemm_dt) if use_f32 else wc
                    term_sv = (wc_g @ sv_c).astype(xp.float64) if use_f32 else (wc_g @ sv_c)
                    term_d = w1_c[:, c : c + 1] * d64_s
                    attr_s[:, c, :] += (term_r - term_sv + term_d) * wd64_s
            attr_out[rem] = to_host(attr_s)
            err = np.max(np.abs(est_s - y_diff[rem]), axis=1)
            tol = rel_tol * (1.0 + np.max(np.abs(y_diff[rem]), axis=1))
            rem = rem[err > tol]
        return attr_out

    dot_r = (z_r_w @ sv.T).astype(xp.float64) if use_f32 else (z_r_w @ sv.T)
    dot_x = (z_x_w @ sv.T).astype(xp.float64) if use_f32 else (z_x_w @ sv.T)
    dot_d = (w_delta @ sv.T).astype(xp.float64) if use_f32 else (w_delta @ sv.T)
    c_mat = xp.maximum(r_norm2[:, None] + sv_w2[None, :] - 2.0 * dot_r, 0.0)
    dx2_mat = xp.maximum(x_norm2[:, None] + sv_w2[None, :] - 2.0 * dot_x, 0.0)
    b_mat = 2.0 * (zr_wd[:, None] - dot_d)

    k_x, _ = _kernel_g_and_deriv_xp(spec, dx2_mat, xp)
    k_r, _ = _kernel_g_and_deriv_xp(spec, c_mat, xp)
    f_x = to_host(k_x @ dc.T) + km.intercept[None, :]
    f_r = to_host(k_r @ dc.T) + km.intercept[None, :]
    y_diff = link.apply(f_x) - link.apply(f_r)

    w0 = xp.zeros((n_b, n_out, n_sv), dtype=xp.float64)
    w1 = xp.zeros((n_b, n_out), dtype=xp.float64)
    rem = np.where(to_host(a_vec) > 1e-24)[0]

    for n_sub in (1, 2, 4, 8, 16, 32):
        if rem.size == 0:
            break
        rem_xp = xp.asarray(rem)
        a_s = a_vec[rem_xp]
        b_s = b_mat[rem_xp]
        c_s = c_mat[rem_xp]
        w0_s = xp.zeros((rem.size, n_out, n_sv), dtype=xp.float64)
        w1_s = xp.zeros((rem.size, n_out), dtype=xp.float64)
        t_grid, wt_grid = _composite_gl_grid(n_sub)
        for t_q, wt_q in zip(t_grid, wt_grid):
            tf = float(t_q)
            tw = 2.0 * float(wt_q)
            u_t = xp.maximum(a_s[:, None] * (tf * tf) + b_s * tf + c_s, 0.0)
            k_t, dk_t = _kernel_g_and_deriv_xp(spec, u_t, xp)
            f_t = to_host(k_t @ dc.T) + km.intercept[None, :]
            if coupled:
                jac = xp.asarray(link.jacobian(f_t), dtype=xp.float64)
                j_dc = xp.matmul(jac, dc)
                term = (tw * dk_t[:, None, :]) * j_dc
                w0_s += term
                w1_s += tf * xp.sum(term, axis=2)
            else:
                der = xp.asarray(link.derivative(f_t), dtype=xp.float64)
                w1_s += (tw * tf) * der * (dk_t @ dc.T)
                w0_s += (tw * der[:, :, None]) * (dk_t[:, None, :] * dc[None, :, :])
        w0[rem_xp] = w0_s
        w1[rem_xp] = w1_s
        est = to_host(a_s[:, None] * w1_s + 0.5 * xp.sum(w0_s * b_s[:, None, :], axis=2))
        err = np.max(np.abs(est - y_diff[rem]), axis=1)
        tol = rel_tol * (1.0 + np.max(np.abs(y_diff[rem]), axis=1))
        rem = rem[err > tol]

    attr = xp.zeros((n_b, n_out, n_feat), dtype=xp.float64)
    active = (a_vec > 1e-24)[:, None]
    for c in range(n_out):
        w0_c = w0[:, c, :]
        term_r = xp.sum(w0_c, axis=1, keepdims=True) * z_r64
        w0_g = w0_c.astype(gemm_dt) if use_f32 else w0_c
        term_sv = (w0_g @ sv).astype(xp.float64) if use_f32 else (w0_g @ sv)
        term_d = w1[:, c : c + 1] * delta64
        raw = (term_r - term_sv + term_d) * w_delta64
        attr[:, c, :] = xp.where(active, raw, 0.0)
    return to_host(attr)


def _normalize_references(
    reference: str | np.ndarray | None,
    x_arr: np.ndarray,
    km: KernelModel | KernelEnsemble,
) -> np.ndarray:
    """Normalize ``reference`` to raw-input array of shape ``(N, K, D)``."""
    n_q, n_feat = x_arr.shape
    if reference is None:
        return np.zeros((n_q, 1, n_feat), dtype=np.float64)
    if isinstance(reference, str):
        if reference == "zero":
            return np.zeros((n_q, 1, n_feat), dtype=np.float64)
        if reference == "mean":
            if isinstance(km, KernelEnsemble):
                total_sv = 0
                acc = np.zeros(n_feat, dtype=np.float64)
                for m in km.models:
                    m_mean = np.mean(m.support_vectors, axis=0, dtype=np.float64)
                    if m.input_transform is not None:
                        m_mean = m_mean * m.input_transform.scale + m.input_transform.shift
                    acc += m_mean * m.n_support
                    total_sv += m.n_support
                sv_mean = acc / max(1, total_sv)
            else:
                sv_mean = np.mean(km.support_vectors, axis=0, dtype=np.float64)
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


DEFAULT_GPU_SV_CHUNK = 16_384


def _resolve_sv_chunk(sv_chunk: int | None, n_support: int, resolved: ResolvedBackend) -> int:
    if sv_chunk is not None:
        if sv_chunk <= 0:
            raise ValueError(f"sv_chunk must be positive, got {sv_chunk}.")
        return min(int(sv_chunk), max(1, n_support))
    if resolved == "cupy" and n_support > 32_768:
        return DEFAULT_GPU_SV_CHUNK
    return max(1, n_support)


class KernelExplainer:
    """Persistent explainer keeping model support vectors resident on CPU or CUDA GPU.

    Recommended when calling :meth:`explain` repeatedly across query chunks on large
    kernel machines (e.g. hundreds of thousands of support vectors), avoiding repeated
    host-to-GPU uploads of ``support_vectors``. Automatically chunks over support
    vectors (``sv_chunk``) to keep peak GPU VRAM bounded, and scopes CuPy's float32
    TF32 compute mode cleanly around every call.

    Use as a context manager (``with KernelExplainer(model) as exp:``) or call
    :meth:`close` when finished to release device buffers.
    """

    def __init__(
        self,
        model: Any,
        *,
        output: Literal["auto", "margin", "probability"] = "auto",
        backend: BackendName = "auto",
        dtype: DTypeName | np.dtype | type = "auto",
        sv_chunk: int | None = None,
        tf32: bool = False,
    ) -> None:
        self._km = to_kernel_model(model, output=output)
        self._resolved = resolve_backend(
            backend, work_size=64 * self._km.n_support * self._km.n_features
        )
        self._xp = get_xp(self._resolved)
        req_dt = resolve_dtype(dtype, self._km.sv_dtype)
        # Skip mixed fp32 on CPU (x86 Numba/scalar loops get no benefit); use mixed fp32/fp64 on GPU
        self._use_f32 = self._resolved == "cupy" and req_dt == np.float32
        self._gemm_dt = self._xp.float32 if self._use_f32 else self._xp.float64
        self._tf32 = bool(tf32)
        self._closed = False
        self._members: tuple[KernelExplainer, ...] | None = None

        if isinstance(self._km, KernelEnsemble):
            self._members = tuple(
                KernelExplainer(
                    m,
                    backend=self._resolved,
                    dtype=dtype,
                    sv_chunk=sv_chunk,
                    tf32=self._tf32,
                )
                for m in self._km.models
            )
            self._sv_chunk = max(m.sv_chunk for m in self._members)
            self._sv_xp = None
            self._dc_xp = None
            self._intercept_xp = None
            self._w_xp = None
            self._sv_w2_xp = None
            return

        self._sv_chunk = _resolve_sv_chunk(sv_chunk, self._km.n_support, self._resolved)

        # Upload support vectors and precompute row norms in chunks so GPU peak VRAM
        # never spikes with a full-size float64 SV copy or SV**2 temporary.
        xp = self._xp
        n_sv = self._km.n_support
        upload_chunk = min(self._sv_chunk, DEFAULT_GPU_SV_CHUNK)
        if self._resolved == "cupy":
            self._sv_xp = xp.empty(self._km.support_vectors.shape, dtype=self._gemm_dt)
            for s0 in range(0, n_sv, upload_chunk):
                s1 = min(s0 + upload_chunk, n_sv)
                self._sv_xp[s0:s1] = xp.asarray(
                    self._km.support_vectors[s0:s1], dtype=self._gemm_dt
                )
        else:
            self._sv_xp = xp.asarray(self._km.support_vectors, dtype=self._gemm_dt)

        self._dc_xp = xp.asarray(self._km.dual_coef, dtype=xp.float64)
        self._intercept_xp = xp.asarray(self._km.intercept, dtype=xp.float64)
        self._w_xp = (
            xp.asarray(self._km.kernel.feature_weights, dtype=xp.float64)
            if self._km.kernel.feature_weights is not None
            else None
        )

        self._sv_w2_xp: Any | None = None
        if self._km.kernel.kind in ("rbf", "rational_quadratic", "matern"):
            sv_w2 = xp.empty((n_sv,), dtype=xp.float64)
            for s0 in range(0, n_sv, upload_chunk):
                s1 = min(s0 + upload_chunk, n_sv)
                sv_blk = (
                    self._sv_xp[s0:s1].astype(xp.float64)
                    if self._use_f32
                    else self._sv_xp[s0:s1]
                )
                if self._w_xp is not None:
                    sv_w2[s0:s1] = xp.sum(sv_blk * sv_blk * self._w_xp[None, :], axis=1)
                else:
                    sv_w2[s0:s1] = xp.sum(sv_blk * sv_blk, axis=1)
            self._sv_w2_xp = sv_w2

    @property
    def model(self) -> KernelModel | KernelEnsemble:
        return self._km

    @property
    def backend(self) -> ResolvedBackend:
        return self._resolved

    @property
    def dtype(self) -> np.dtype:
        return np.dtype(np.float32) if self._use_f32 else np.dtype(np.float64)

    @property
    def sv_chunk(self) -> int:
        return self._sv_chunk

    @property
    def tf32(self) -> bool:
        return self._tf32

    def close(self, *, free_pool: bool = True) -> None:
        """Release device buffers (and optionally clear CuPy's memory pool)."""
        if self._closed:
            return
        self._closed = True
        if self._members is not None:
            for member in self._members:
                member.close(free_pool=False)
            self._members = None
        self._sv_xp = None
        self._dc_xp = None
        self._intercept_xp = None
        self._w_xp = None
        self._sv_w2_xp = None
        if free_pool and self._resolved == "cupy":
            self._xp.get_default_memory_pool().free_all_blocks()

    def __enter__(self) -> KernelExplainer:  # noqa: PYI034
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.close()

    def explain(
        self,
        X: np.ndarray,
        reference: str | np.ndarray | None = "zero",
        *,
        method: ExplainMethod = "ig",
        space: AttrSpace = "output",
        batch_size: int = 512,
    ) -> np.ndarray:
        """Compute attributions for ``X`` reusing the explainer's resident model weights."""
        if self._closed:
            raise RuntimeError("KernelExplainer has been closed.")
        if method not in ("ig", "deeplift", "shapley"):
            raise ValueError(f"method must be 'ig', 'deeplift', or 'shapley', got {method!r}.")
        if space not in ("output", "linear", "output_rescale"):
            raise ValueError(
                f"space must be 'output', 'linear', or 'output_rescale', got {space!r}."
            )
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}.")

        if isinstance(self._km, KernelEnsemble):
            assert self._members is not None
            ens = self._km
            x_raw = np.asarray(X, dtype=np.float64)
            was_1d = x_raw.ndim == 1
            if was_1d:
                x_raw = x_raw[None, :]
            if x_raw.ndim != 2 or x_raw.shape[1] != ens.n_features:
                raise ValueError(
                    f"Expected X with {ens.n_features} features, got shape {x_raw.shape}."
                )
            ref_3d = _normalize_references(reference, x_raw, ens)
            acc = np.zeros((x_raw.shape[0], ens.n_outputs, ens.n_features), dtype=np.float64)
            for member_exp, w in zip(self._members, ens.weights):
                phi_m = member_exp.explain(
                    x_raw,
                    reference=ref_3d,
                    method=method,
                    space=space,
                    batch_size=batch_size,
                )
                if phi_m.ndim == 2:
                    phi_m = phi_m[:, None, :]
                acc += float(w) * phi_m
            if ens.squeeze_output and ens.n_outputs == 1:
                acc = acc[:, 0, :]
                return acc[0] if was_1d else acc
            return acc[0] if was_1d else acc

        km = self._km
        if method == "shapley" and km.kernel.kind not in ("linear", "poly", "rbf", "laplacian"):
            raise ValueError(
                "Exact polynomial-time interventional Shapley (method='shapley') is supported for "
                f"factorizing/polynomial kernels ('linear', 'poly', 'rbf', 'laplacian'); got "
                f"kernel={km.kernel.kind!r}. Use method='ig' or method='deeplift' for this kernel."
            )
        if method == "shapley" and space == "output" and not km.output_link.is_affine:
            raise ValueError(
                f"Exact polynomial-time interventional Shapley is only tractable in linear/affine "
                f"margin space, not through nonlinear output link {km.output_link.kind!r}. "
                "Use space='linear' for exact margin-space Shapley, or space='output_rescale' to "
                "explicitly rescale margin-space Shapley values by the DeepLIFT secant multiplier."
            )
        if km.output_link.is_coupled and space != "linear" and (
            method != "ig" or space == "output_rescale"
        ):
            raise ValueError(
                f"Coupled multi-class output link {km.output_link.kind!r} does not admit "
                "elementwise secant rescaling. Use method='ig' with space='output' (exact path "
                "Jacobian) or space='linear' (raw margin space)."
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

        z_x_all = km.transform_inputs(x_raw)
        z_r_flat = km.transform_inputs(ref_3d.reshape(n_pairs, km.n_features))
        z_x_flat = np.repeat(z_x_all, n_ref, axis=0)

        xp = self._xp
        pair_out = np.empty((n_pairs, km.n_outputs, km.n_features), dtype=np.float64)
        use_nonlinear_ig = method == "ig" and space == "output" and not km.output_link.is_affine
        apply_rescale = (
            not use_nonlinear_ig
            and space in ("output", "output_rescale")
            and km.output_link.kind != "identity"
        )
        eff_batch = (
            max(1, min(batch_size, 8_000_000 // max(1, km.n_outputs * self._sv_chunk)))
            if use_nonlinear_ig
            else batch_size
        )

        if self._resolved == "cupy":
            from kernelexplain.backends.cupy import cupy_tf32_scope

            tf32_ctx = cupy_tf32_scope(self._tf32)
        else:
            tf32_ctx = nullcontext()

        with tf32_ctx:
            for start in range(0, n_pairs, eff_batch):
                end = min(start + eff_batch, n_pairs)
                zx_b = xp.asarray(z_x_flat[start:end], dtype=self._gemm_dt)
                zr_b = xp.asarray(z_r_flat[start:end], dtype=self._gemm_dt)

                if use_nonlinear_ig:
                    pair_out[start:end] = _explain_batch_ig_nonlinear_link_xp(
                        km,
                        zx_b,
                        zr_b,
                        self._sv_xp,
                        self._dc_xp,
                        self._w_xp,
                        self._sv_w2_xp,
                        xp,
                        sv_chunk=self._sv_chunk,
                    )
                    continue

                a_b, fx_b, fr_b = _explain_batch_linear_chunked_xp(
                    km,
                    zx_b,
                    zr_b,
                    self._sv_xp,
                    self._dc_xp,
                    self._intercept_xp,
                    self._w_xp,
                    self._sv_w2_xp,
                    method,
                    self._resolved,
                    xp,
                    self._sv_chunk,
                )
                a_host = to_host(a_b)
                if apply_rescale:
                    scale = km.output_link.rescale_multiplier(to_host(fx_b), to_host(fr_b))
                    a_host = a_host * scale[:, :, None]
                pair_out[start:end] = a_host

        out = pair_out.reshape(n_q, n_ref, km.n_outputs, km.n_features).mean(axis=1)
        if km.squeeze_output and km.n_outputs == 1:
            out = out[:, 0, :]
            return out[0] if was_1d else out
        return out[0] if was_1d else out


def explain(
    model: Any,
    X: np.ndarray,
    reference: str | np.ndarray | None = "zero",
    *,
    method: ExplainMethod = "ig",
    space: AttrSpace = "output",
    output: Literal["auto", "margin", "probability"] = "auto",
    backend: BackendName = "auto",
    dtype: DTypeName | np.dtype | type = "auto",
    batch_size: int = 512,
    sv_chunk: int | None = None,
    tf32: bool = False,
) -> np.ndarray:
    """Compute exact closed-form feature attributions for any kernel SVM / SVR / KRR / GP.

    For repeated calls over many query batches on large models, prefer
    :class:`KernelExplainer` to keep support vectors resident on the GPU.

    Parameters
    ----------
    model : KernelModel | sklearn/cuML estimator | Pipeline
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
    space : {"output", "linear", "output_rescale"}
        - ``"output"`` (default): exact output-space attribution through ``output_link``:
          for ``method="ig"`` with a nonlinear/coupled link (e.g. Platt sigmoid, ``ovr_sigmoid``,
          ``expm1``), evaluates the true path integral of ``J(f(t)) @ grad f(t)`` in 1D scalar
          space (one GEMM in ``D``); for ``method="deeplift"``, applies the exact DeepLIFT
          secant Rescale rule; for ``method="shapley"``, exact polynomial-time Shapley is only
          defined for linear/affine links (raises ``ValueError`` on nonlinear links).
        - ``"linear"``: exact attributions in raw linear-margin space (prior to ``output_link``).
        - ``"output_rescale"``: explicitly rescale linear-margin attributions by the DeepLIFT
          secant multiplier ``(link(f_x) - link(f_r)) / (f_x - f_r)`` (opt-in approximation for
          ``method="shapley"`` or fast rescaled ``method="ig"`` on uncoupled nonlinear links).
    output : {"auto", "margin", "probability"}
        Passed to :func:`~kernelexplain.adapters.from_sklearn`.
    backend : {"auto", "cpu", "cupy"}
        Execution backend. ``"auto"`` uses CuPy GPU when available and the workload is
        large enough, otherwise parallel Numba + BLAS on CPU.
    dtype : {"auto", "float64", "float32"}
        Compute precision for GPU GEMMs & kernels. ``"auto"`` uses mixed ``float32``/``float64``
        on CuPy GPU when ``model.support_vectors`` is ``float32``, otherwise ``float64``.
        CPU execution always uses ``float64`` for Numba scalar kernels (no FP32 CPU speedup).
    batch_size : int
        Number of ``(query, ref)`` pairs processed per batched GEMM chunk.
    sv_chunk : int | None
        Maximum number of support vectors processed per chunk. ``None`` defaults to
        ``16_384`` on CuPy when ``n_support > 32_768``, otherwise all support vectors at once.
    tf32 : bool
        If ``True``, allow TensorFloat-32 on Ampere+ NVIDIA GPUs for ``float32`` GEMMs
        (default ``False`` for strict IEEE FP32 fidelity).
    """
    km = to_kernel_model(model, output=output)
    x_raw = np.asarray(X, dtype=np.float64)
    n_q = 1 if x_raw.ndim == 1 else (x_raw.shape[0] if x_raw.ndim == 2 else 1)
    n_ref = (
        reference.shape[0]
        if isinstance(reference, np.ndarray) and reference.ndim == 2
        else (
            reference.shape[1]
            if isinstance(reference, np.ndarray) and reference.ndim == 3
            else 1
        )
    )
    resolved = resolve_backend(backend, work_size=n_q * n_ref * km.n_support * km.n_features)
    explainer = KernelExplainer(
        km,
        backend=resolved,
        dtype=dtype,
        sv_chunk=sv_chunk,
        tf32=tf32,
    )
    try:
        return explainer.explain(
            X,
            reference=reference,
            method=method,
            space=space,
            batch_size=batch_size,
        )
    finally:
        explainer.close(free_pool=False)
