"""Exact closed-form Integrated Gradients and DeepLIFT attribution for kernel machines.

Vectorized into batched BLAS GEMMs across queries/references with seamless NumPy (CPU),
Numba (parallel CPU), and CuPy (CUDA GPU) dispatch.
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np

from kernelexplain.adapters import to_kernel_model
from kernelexplain.backend import (
    BackendName,
    ResolvedBackend,
    get_xp_and_erfcx,
    numba_available,
    resolve_backend,
    to_host,
)
from kernelexplain.ir import KernelModel, KernelSpec

ExplainMethod = Literal["ig", "deeplift"]
AttrSpace = Literal["output", "linear"]

# Precomputed 32-point Gauss-Legendre nodes/weights on [0, 1] for smooth radial kernels (RQ, Matérn)
_GL_X, _GL_W = np.polynomial.legendre.leggauss(32)
_GL_T = np.ascontiguousarray(0.5 * (_GL_X + 1.0), dtype=np.float64)
_GL_WT = np.ascontiguousarray(0.5 * _GL_W, dtype=np.float64)
_SQRT_PI_HALF = float(0.5 * np.sqrt(np.pi))


def _phi_exp_moments_xp(u: Any, xp: Any) -> tuple[Any, Any, Any, Any]:
    """Compute stable moments ``phi_k(u) = int_0^1 t^(k-1) exp(-u t) dt`` for k=1..4."""
    small = xp.abs(u) < 1e-3
    u_safe = xp.where(small, 1.0, u)
    u_clip = xp.clip(u_safe, -500.0, 500.0)
    eu = xp.exp(-u_clip)

    p1_big = -xp.expm1(-u_clip) / u_safe
    p2_big = (p1_big - eu) / u_safe
    p3_big = (2.0 * p2_big - eu) / u_safe
    p4_big = (3.0 * p3_big - eu) / u_safe

    u2 = u * u
    u3 = u2 * u
    p1_sm = 1.0 - u / 2.0 + u2 / 6.0 - u3 / 24.0
    p2_sm = 0.5 - u / 3.0 + u2 / 8.0 - u3 / 30.0
    p3_sm = 1.0 / 3.0 - u / 4.0 + u2 / 10.0 - u3 / 36.0
    p4_sm = 0.25 - u / 5.0 + u2 / 12.0 - u3 / 42.0

    return (
        xp.where(small, p1_sm, p1_big),
        xp.where(small, p2_sm, p2_big),
        xp.where(small, p3_sm, p3_big),
        xp.where(small, p4_sm, p4_big),
    )


def _rbf_ig_integrals_xp(
    gamma: float,
    a_vec: Any,
    b_mat: Any,
    c_mat: Any,
    k_r: Any,
    k_x: Any,
    xp: Any,
    erfcx_fn: Any,
) -> tuple[Any, Any]:
    """Batched exact closed-form Gaussian path integrals ``(I0, I1)`` of shape ``(B, n_sv)``.

    Evaluates only two ``erfcx(|z0|)`` / ``erfcx(|z1|)`` calls per element across all
    three sign regimes (zero overflow/underflow). On NumPy CPU, skips the small-regime
    expansion when unused and evaluates ``exp(-gamma * kappa)`` only on crossing entries.
    """
    ga = gamma * a_vec  # (B,)
    small_mask = ga < 1e-7  # (B,)

    if xp is np:
        # Pure-NumPy CPU path: avoid redundant work across regimes
        n_b, n_sv = b_mat.shape
        i0 = np.empty((n_b, n_sv), dtype=np.float64)
        i1 = np.empty((n_b, n_sv), dtype=np.float64)

        has_small = bool(np.any(small_mask))
        has_big = not bool(np.all(small_mask))

        if has_big:
            big_idx = np.flatnonzero(~small_mask)
            a_b = a_vec[big_idx]
            ga_b = ga[big_idx]
            b_b = b_mat[big_idx]
            c_b = c_mat[big_idx]
            kr_b = k_r[big_idx]
            kx_b = k_x[big_idx]

            s_ga = np.sqrt(ga_b)[:, None]
            mu = b_b / (2.0 * a_b[:, None])
            z0 = s_ga * mu
            z1 = s_ga * (1.0 + mu)

            ez0 = erfcx_fn(np.abs(z0))
            ez1 = erfcx_fn(np.abs(z1))

            kr_ez0 = kr_b * ez0
            kx_ez1 = kx_b * ez1
            val = np.empty_like(kr_ez0)
            pos = z0 >= 0.0
            neg = z1 <= 0.0
            mid = (~pos) & (~neg)

            val[pos] = kr_ez0[pos] - kx_ez1[pos]
            val[neg] = kx_ez1[neg] - kr_ez0[neg]
            if np.any(mid):
                a_col = np.broadcast_to(a_b[:, None], b_b.shape)
                kappa_mid = np.maximum(c_b[mid] - (b_b[mid] * b_b[mid]) / (4.0 * a_col[mid]), 0.0)
                val[mid] = 2.0 * np.exp(-gamma * kappa_mid) - kr_ez0[mid] - kx_ez1[mid]

            i0_b = (_SQRT_PI_HALF / s_ga) * val
            i1_b = (kr_b - kx_b) / (2.0 * ga_b[:, None]) - mu * i0_b
            i0[big_idx] = i0_b
            i1[big_idx] = i1_b

        if has_small:
            sm_idx = np.flatnonzero(small_mask)
            p1, p2, p3, p4 = _phi_exp_moments_xp(gamma * b_mat[sm_idx], np)
            ga_col = ga[sm_idx, None]
            kr_s = k_r[sm_idx]
            i0[sm_idx] = kr_s * (p1 - ga_col * p3)
            i1[sm_idx] = kr_s * (p2 - ga_col * p4)

        return i0, i1

    # CuPy GPU path: branchless, zero host-device syncs, only 2 erfcx calls per element
    ga_safe = xp.where(small_mask, 1.0, ga)
    a_safe = xp.where(small_mask, 1.0, a_vec)

    s_ga = xp.sqrt(ga_safe)[:, None]
    mu = b_mat / (2.0 * a_safe[:, None])
    kappa = xp.maximum(c_mat - (b_mat * b_mat) / (4.0 * a_safe[:, None]), 0.0)
    z0 = s_ga * mu
    z1 = s_ga * (1.0 + mu)

    ez0 = erfcx_fn(xp.abs(z0))
    ez1 = erfcx_fn(xp.abs(z1))

    kr_ez0 = k_r * ez0
    kx_ez1 = k_x * ez1
    val_pos = kr_ez0 - kx_ez1
    val_neg = kx_ez1 - kr_ez0
    val_mid = 2.0 * xp.exp(-gamma * kappa) - kr_ez0 - kx_ez1

    pref = _SQRT_PI_HALF / s_ga
    i0_big = pref * xp.where(z0 >= 0.0, val_pos, xp.where(z1 <= 0.0, val_neg, val_mid))
    i1_big = (k_r - k_x) / (2.0 * ga_safe[:, None]) - mu * i0_big

    u = gamma * b_mat
    p1, p2, p3, p4 = _phi_exp_moments_xp(u, xp)
    ga_col = ga[:, None]
    i0_sm = k_r * (p1 - ga_col * p3)
    i1_sm = k_r * (p2 - ga_col * p4)

    use_sm = small_mask[:, None]
    return xp.where(use_sm, i0_sm, i0_big), xp.where(use_sm, i1_sm, i1_big)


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


def _laplacian_ig_batch_cpu(
    km: KernelModel,
    z_x: np.ndarray,
    z_r: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pure-NumPy exact piecewise-linear interval Integrated Gradients for Laplacian (L1)."""
    spec = km.kernel
    sv = km.support_vectors
    dc = km.dual_coef
    n_b, n_feat = z_x.shape
    n_sv = sv.shape[0]
    w_vec = np.ones(n_feat, dtype=np.float64) if spec.feature_weights is None else spec.feature_weights

    attr = np.zeros((n_b, km.n_outputs, n_feat), dtype=np.float64)
    f_x = np.empty((n_b, km.n_outputs), dtype=np.float64)
    f_r = np.empty((n_b, km.n_outputs), dtype=np.float64)

    for b_idx in range(n_b):
        xb = z_x[b_idx]
        rb = z_r[b_idx]
        delta = xb - rb
        u_x = np.abs(xb[None, :] - sv) @ w_vec
        u_r = np.abs(rb[None, :] - sv) @ w_vec
        k_x = spec.scale * np.exp(-spec.gamma * u_x)
        k_r = spec.scale * np.exp(-spec.gamma * u_r)
        f_x[b_idx] = dc @ k_x + km.intercept
        f_r[b_idx] = dc @ k_r + km.intercept

        nonzero = np.abs(delta) > 1e-15
        if not np.any(nonzero):
            continue
        for i in range(n_sv):
            ts = (sv[i, nonzero] - rb[nonzero]) / delta[nonzero]
            valid = ts[(ts > 0.0) & (ts < 1.0)]
            knots = (
                np.array([0.0, 1.0], dtype=np.float64)
                if valid.size == 0
                else np.concatenate([[0.0], np.sort(valid), [1.0]])
            )
            sv_contrib = np.zeros(n_feat, dtype=np.float64)
            for m_idx in range(knots.shape[0] - 1):
                t0, t1 = float(knots[m_idx]), float(knots[m_idx + 1])
                dt = t1 - t0
                if dt <= 1e-15:
                    continue
                t_mid = 0.5 * (t0 + t1)
                sgn = np.sign((rb + t_mid * delta) - sv[i])
                slope_vec = w_vec * sgn * delta
                slope = float(np.sum(slope_vec))
                d1_0 = float(np.sum(w_vec * np.abs((rb + t0 * delta) - sv[i])))
                p1, _, _, _ = _phi_exp_moments_xp(np.array([spec.gamma * slope * dt]), np)
                seg_int = dt * np.exp(-spec.gamma * d1_0) * float(p1[0])
                sv_contrib += (-spec.scale * spec.gamma * seg_int) * slope_vec
            attr[b_idx] += dc[:, i : i + 1] * sv_contrib[None, :]
    return attr, f_x, f_r


def _explain_batch_linear_xp(
    km: KernelModel,
    z_x: Any,
    z_r: Any,
    sv: Any,
    dc: Any,
    intercept: Any,
    w_vec: Any | None,
    sv_w2: Any | None,
    gl_t: Any | None,
    gl_wt: Any | None,
    method: ExplainMethod,
    resolved: ResolvedBackend,
    xp: Any,
    erfcx_fn: Any,
) -> tuple[Any, Any, Any]:
    """Compute exact linear-space attributions for a batch ``(B, D)`` on ``xp``.

    Returns ``(attr[B, C, D], f_x[B, C], f_r[B, C])`` on ``xp``.
    """
    spec = km.kernel
    n_b, n_feat = z_x.shape
    n_out = dc.shape[0]
    delta = z_x - z_r  # (B, D)

    # 1. Dot-product kernels: exact IG == exact DeepLIFT (2 + C batched GEMMs)
    if spec.kind in ("linear", "poly", "sigmoid"):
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

    # 2. Laplacian (L1) kernel
    if spec.kind == "laplacian":
        if method == "ig":
            if resolved == "numba" or (resolved == "cupy" and numba_available()):
                from kernelexplain.numba_backend import laplacian_ig_batch_numba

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
            else:
                a_cpu, fx_cpu, fr_cpu = _laplacian_ig_batch_cpu(km, to_host(z_x), to_host(z_r))
            return xp.asarray(a_cpu), xp.asarray(fx_cpu), xp.asarray(fr_cpu)

        if resolved == "numba":
            from kernelexplain.numba_backend import laplacian_deeplift_batch_numba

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

        if resolved == "cupy":
            from kernelexplain.cupy_backend import laplacian_deeplift_batch_cupy

            return laplacian_deeplift_batch_cupy(
                spec.gamma, spec.scale, sv, dc, intercept, w_vec, z_x, z_r
            )

        # Batched DeepLIFT for L1 on pure NumPy fallback
        dx = xp.abs(z_x[:, None, :] - sv[None, :, :])  # (B, n_sv, D)
        dr = xp.abs(z_r[:, None, :] - sv[None, :, :])
        if w_vec is not None:
            u_x = xp.tensordot(dx, w_vec, axes=([2], [0]))  # (B, n_sv)
            u_r = xp.tensordot(dr, w_vec, axes=([2], [0]))
        else:
            u_x = xp.sum(dx, axis=2)
            u_r = xp.sum(dr, axis=2)
        k_x = spec.scale * xp.exp(-spec.gamma * u_x)
        k_r = spec.scale * xp.exp(-spec.gamma * u_r)
        f_x = k_x @ dc.T + intercept[None, :]
        f_r = k_r @ dc.T + intercept[None, :]
        mult = _secant_multiplier_xp(spec, u_x, u_r, xp)  # (B, n_sv)
        dh = dx - dr  # (B, n_sv, D)
        if w_vec is not None:
            dh = dh * w_vec[None, None, :]
        attr = xp.empty((n_b, n_out, n_feat), dtype=xp.float64)
        for c in range(n_out):
            dm = mult * dc[c][None, :]  # (B, n_sv)
            attr[:, c, :] = xp.einsum("bs,bsd->bd", dm, dh)
        return attr, f_x, f_r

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
        if resolved == "numba":
            from kernelexplain.numba_backend import rbf_ig_weights_numba

            w0, w1_dc = rbf_ig_weights_numba(
                spec.gamma, spec.scale, a_vec, b_mat, c_mat, k_r, k_x, dc
            )
        elif resolved == "cupy":
            from kernelexplain.cupy_backend import rbf_ig_weights_cupy

            w0, w1_dc = rbf_ig_weights_cupy(
                spec.gamma, spec.scale, a_vec, b_mat, c_mat, k_r, k_x, dc
            )
        else:
            raw_k_r = k_r / spec.scale if spec.scale != 1.0 else k_r
            raw_k_x = k_x / spec.scale if spec.scale != 1.0 else k_x
            i0, i1 = _rbf_ig_integrals_xp(
                spec.gamma, a_vec, b_mat, c_mat, raw_k_r, raw_k_x, xp, erfcx_fn
            )
            coef = -2.0 * spec.gamma * spec.scale
            w0 = coef * i0
            w1_dc = (coef * i1) @ dc.T
    else:
        assert gl_t is not None and gl_wt is not None
        if resolved == "numba":
            from kernelexplain.numba_backend import radial_gl_weights_numba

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
                gl_t,
                gl_wt,
            )
        elif resolved == "cupy":
            from kernelexplain.cupy_backend import radial_gl_weights_cupy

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
                gl_t,
                gl_wt,
            )
        else:
            # Smooth radial kernels (rational_quadratic, matern): 1D scalar 32-pt GL over (B, n_sv)
            w0 = xp.zeros((n_b, sv.shape[0]), dtype=xp.float64)
            w1 = xp.zeros((n_b, sv.shape[0]), dtype=xp.float64)
            a_col = a_vec[:, None]
            for q_idx in range(32):
                t_val = gl_t[q_idx]
                wt_val = gl_wt[q_idx]
                u_q = xp.maximum(a_col * (t_val * t_val) + b_mat * t_val + c_mat, 0.0)
                _, gp_q = _kernel_g_and_deriv_xp(spec, u_q, xp)
                w0 += (2.0 * wt_val) * gp_q
                w1 += (2.0 * wt_val * t_val) * gp_q
            w1_dc = w1 @ dc.T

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
    method : {"ig", "deeplift"}
        - ``"ig"`` (default): exact analytical input-space Integrated Gradients.
        - ``"deeplift"``: exact single-step distance-space DeepLIFT secant multiplier.
    space : {"output", "linear"}
        ``"output"`` propagates attributions through ``output_link`` (e.g. Platt sigmoid,
        ``expm1``) so completeness holds in output space; ``"linear"`` returns raw margin
        attributions.
    output : {"auto", "margin", "probability"}
        Passed to :func:`~kernelexplain.adapters.from_sklearn`.
    backend : {"auto", "numpy", "numba", "cupy"}
        Execution backend. ``"auto"`` uses CuPy GPU when available and the workload is
        large enough, otherwise parallel Numba + BLAS on CPU (falling back to pure NumPy).
    batch_size : int
        Number of ``(query, ref)`` pairs processed per batched GEMM chunk.
    """
    if method not in ("ig", "deeplift"):
        raise ValueError(f"method must be 'ig' or 'deeplift', got {method!r}.")
    if space not in ("output", "linear"):
        raise ValueError(f"space must be 'output' or 'linear', got {space!r}.")
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}.")

    km = to_kernel_model(model, output=output)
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
    xp, erfcx_fn = get_xp_and_erfcx(resolved)

    z_x_all = km.transform_inputs(x_raw)
    z_r_flat = km.transform_inputs(ref_3d.reshape(n_pairs, km.n_features))
    z_x_flat = np.repeat(z_x_all, n_ref, axis=0)

    # Bound batch_size for 3D Laplacian DeepLIFT tensor (B, n_sv, D) on pure NumPy fallback
    eff_batch = batch_size
    if km.kernel.kind == "laplacian" and method == "deeplift" and resolved == "numpy":
        max_b = max(1, int(64_000_000 // max(1, km.n_support * km.n_features * 8)))
        eff_batch = min(eff_batch, max_b)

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

    gl_t_xp = None
    gl_wt_xp = None
    if method == "ig" and km.kernel.kind in ("rational_quadratic", "matern"):
        gl_t_xp = _GL_T
        gl_wt_xp = _GL_WT

    pair_out = np.empty((n_pairs, km.n_outputs, km.n_features), dtype=np.float64)
    apply_link = space == "output" and km.output_link.kind != "identity"

    for start in range(0, n_pairs, eff_batch):
        end = min(start + eff_batch, n_pairs)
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
            gl_t_xp,
            gl_wt_xp,
            method,
            resolved,
            xp,
            erfcx_fn,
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
