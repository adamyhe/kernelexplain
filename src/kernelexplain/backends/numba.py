"""Parallel Numba CPU kernels for kernelexplain.

Accelerates the CPU-bound elementwise and non-BLAS attribution kernels:
- Exact closed-form RBF Integrated Gradients (fused parallel 2-call ``erfcx``)
- Rational Quadratic and Matérn 1D Gauss-Legendre Integrated Gradients (register-fused)
- Laplacian (L1) Integrated Gradients (exact ``O(D log D)`` knot sweep)
- Laplacian (L1) DeepLIFT (zero 3D-tensor allocation)
- Altschul–Erickson dinucleotide shuffling for arbitrary alphabets
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit, prange

_INV_SQRT_PI = 1.0 / math.sqrt(math.pi)
_SQRT_PI_HALF = 0.5 * math.sqrt(math.pi)
_SQRT_3 = math.sqrt(3.0)
_SQRT_5 = math.sqrt(5.0)


@njit(inline="always")
def _erfcx_pos(x: float) -> float:
    """Scaled complementary error function ``exp(x^2) * erfc(x)`` for ``x >= 0``.

    Matches ``scipy.special.erfcx`` to <= 1.4e-15 relative error across ``[0, +inf)``
    with zero overflow or underflow.
    """
    if x < 4.0:
        return math.exp(x * x) * math.erfc(x)
    if x < 8.0:
        cf = 0.0
        for k in range(30, 0, -1):
            cf = (0.5 * k) / (x + cf)
        return _INV_SQRT_PI / (x + cf)
    if x < 25.0:
        cf = 0.0
        for k in range(16, 0, -1):
            cf = (0.5 * k) / (x + cf)
        return _INV_SQRT_PI / (x + cf)
    cf = 0.0
    for k in range(8, 0, -1):
        cf = (0.5 * k) / (x + cf)
    return _INV_SQRT_PI / (x + cf)


@njit(inline="always")
def _phi1_scalar(u: float) -> float:
    """Stable ``phi_1(u) = int_0^1 exp(-u t) dt``."""
    if abs(u) < 1e-3:
        u2 = u * u
        return 1.0 - 0.5 * u + u2 / 6.0 - (u2 * u) / 24.0
    uc = u
    if uc > 500.0:
        uc = 500.0
    elif uc < -500.0:
        uc = -500.0
    return -math.expm1(-uc) / u


@njit(inline="always")
def _phi_exp_moments_scalar(u: float) -> tuple[float, float, float, float]:
    """Stable moments ``phi_k(u) = int_0^1 t^(k-1) exp(-u t) dt`` for k=1..4."""
    if abs(u) < 1e-3:
        u2 = u * u
        u3 = u2 * u
        p1 = 1.0 - 0.5 * u + u2 / 6.0 - u3 / 24.0
        p2 = 0.5 - u / 3.0 + u2 / 8.0 - u3 / 30.0
        p3 = 1.0 / 3.0 - 0.25 * u + u2 / 10.0 - u3 / 36.0
        p4 = 0.25 - 0.2 * u + u2 / 12.0 - u3 / 42.0
        return p1, p2, p3, p4
    uc = u
    if uc > 500.0:
        uc = 500.0
    elif uc < -500.0:
        uc = -500.0
    eu = math.exp(-uc)
    p1 = -math.expm1(-uc) / u
    p2 = (p1 - eu) / u
    p3 = (2.0 * p2 - eu) / u
    p4 = (3.0 * p3 - eu) / u
    return p1, p2, p3, p4


@njit(inline="always")
def _rbf_pair_weights(
    gamma: float,
    coef: float,
    inv_scale: float,
    a_b: float,
    ga: float,
    s_ga: float,
    inv_2a: float,
    inv_4a: float,
    inv_2ga: float,
    pref: float,
    is_small: bool,
    b_ij: float,
    c_ij: float,
    kr_s: float,
    kx_s: float,
) -> tuple[float, float]:
    """Compute exact RBF IG weights ``(w0, w1)`` for a single ``(query, sv)`` pair."""
    kr = kr_s * inv_scale
    if is_small:
        p1, p2, p3, p4 = _phi_exp_moments_scalar(gamma * b_ij)
        i0 = kr * (p1 - ga * p3)
        i1 = kr * (p2 - ga * p4)
        return coef * i0, coef * i1

    kx = kx_s * inv_scale
    mu = b_ij * inv_2a
    z0 = s_ga * mu
    z1 = s_ga * (1.0 + mu)
    ez0 = _erfcx_pos(abs(z0))
    ez1 = _erfcx_pos(abs(z1))

    if z0 >= 0.0:
        val = kr * ez0 - kx * ez1
    elif z1 <= 0.0:
        val = kx * ez1 - kr * ez0
    else:
        kappa = max(c_ij - b_ij * b_ij * inv_4a, 0.0)
        val = 2.0 * math.exp(-gamma * kappa) - kr * ez0 - kx * ez1

    i0 = pref * val
    i1 = (kr - kx) * inv_2ga - mu * i0
    return coef * i0, coef * i1


@njit(parallel=True, cache=True)
def _rbf_ig_weights_batch_parallel(
    gamma: float,
    scale: float,
    a_vec: np.ndarray,
    b_mat: np.ndarray,
    c_mat: np.ndarray,
    k_r: np.ndarray,
    k_x: np.ndarray,
    dc: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Parallel-over-batch fused RBF IG weights returning ``(w0[B, n_sv], w1_dc[B, C])``."""
    n_b, n_sv = b_mat.shape
    n_out = dc.shape[0]
    w0 = np.empty((n_b, n_sv), dtype=b_mat.dtype)
    w1_dc = np.zeros((n_b, n_out), dtype=np.float64)
    coef = -2.0 * gamma * scale
    inv_scale = 1.0 / scale

    for b in prange(n_b):
        a_b = float(a_vec[b])
        if a_b <= 1e-24:
            for j in range(n_sv):
                w0[b, j] = 0.0
            continue
        ga = gamma * a_b
        is_small = ga < 1e-7
        if is_small:
            s_ga = 1.0
            inv_2a = 0.0
            inv_4a = 0.0
            inv_2ga = 0.0
            pref = 0.0
        else:
            s_ga = math.sqrt(ga)
            inv_2a = 0.5 / a_b
            inv_4a = 0.25 / a_b
            inv_2ga = 0.5 / ga
            pref = _SQRT_PI_HALF / s_ga

        if n_out == 1:
            acc = 0.0
            for j in range(n_sv):
                w0_ij, w1_ij = _rbf_pair_weights(
                    gamma,
                    coef,
                    inv_scale,
                    a_b,
                    ga,
                    s_ga,
                    inv_2a,
                    inv_4a,
                    inv_2ga,
                    pref,
                    is_small,
                    float(b_mat[b, j]),
                    float(c_mat[b, j]),
                    float(k_r[b, j]),
                    float(k_x[b, j]),
                )
                w0[b, j] = w0_ij
                acc += w1_ij * dc[0, j]
            w1_dc[b, 0] = acc
        else:
            for j in range(n_sv):
                w0_ij, w1_ij = _rbf_pair_weights(
                    gamma,
                    coef,
                    inv_scale,
                    a_b,
                    ga,
                    s_ga,
                    inv_2a,
                    inv_4a,
                    inv_2ga,
                    pref,
                    is_small,
                    float(b_mat[b, j]),
                    float(c_mat[b, j]),
                    float(k_r[b, j]),
                    float(k_x[b, j]),
                )
                w0[b, j] = w0_ij
                for c in range(n_out):
                    w1_dc[b, c] += w1_ij * dc[c, j]
    return w0, w1_dc


@njit(parallel=True, cache=True)
def _rbf_ig_weights_sv_parallel(
    gamma: float,
    scale: float,
    a_vec: np.ndarray,
    b_mat: np.ndarray,
    c_mat: np.ndarray,
    k_r: np.ndarray,
    k_x: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Parallel-over-SVs fused RBF IG weights for small batch sizes ``(B < 16)``."""
    n_b, n_sv = b_mat.shape
    w0 = np.empty((n_b, n_sv), dtype=b_mat.dtype)
    w1 = np.empty((n_b, n_sv), dtype=np.float64)
    coef = -2.0 * gamma * scale
    inv_scale = 1.0 / scale

    for b in range(n_b):
        a_b = float(a_vec[b])
        if a_b <= 1e-24:
            for j in prange(n_sv):
                w0[b, j] = 0.0
                w1[b, j] = 0.0
            continue
        ga = gamma * a_b
        is_small = ga < 1e-7
        if is_small:
            s_ga = 1.0
            inv_2a = 0.0
            inv_4a = 0.0
            inv_2ga = 0.0
            pref = 0.0
        else:
            s_ga = math.sqrt(ga)
            inv_2a = 0.5 / a_b
            inv_4a = 0.25 / a_b
            inv_2ga = 0.5 / ga
            pref = _SQRT_PI_HALF / s_ga

        for j in prange(n_sv):
            w0_ij, w1_ij = _rbf_pair_weights(
                gamma,
                coef,
                inv_scale,
                a_b,
                ga,
                s_ga,
                inv_2a,
                inv_4a,
                inv_2ga,
                pref,
                is_small,
                float(b_mat[b, j]),
                float(c_mat[b, j]),
                float(k_r[b, j]),
                float(k_x[b, j]),
            )
            w0[b, j] = w0_ij
            w1[b, j] = w1_ij
    return w0, w1


def rbf_ig_weights_numba(
    gamma: float,
    scale: float,
    a_vec: np.ndarray,
    b_mat: np.ndarray,
    c_mat: np.ndarray,
    k_r: np.ndarray,
    k_x: np.ndarray,
    dc: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact RBF IG weights ``(w0[B, n_sv], w1_dc[B, C])`` using parallel Numba."""
    if b_mat.shape[0] >= 16:
        return _rbf_ig_weights_batch_parallel(gamma, scale, a_vec, b_mat, c_mat, k_r, k_x, dc)
    w0, w1 = _rbf_ig_weights_sv_parallel(gamma, scale, a_vec, b_mat, c_mat, k_r, k_x)
    return w0, w1 @ dc.T


@njit(inline="always")
def _radial_deriv_scalar(
    kind_id: int,
    scale: float,
    length_scale: float,
    alpha: float,
    nu_id: int,
    u: float,
) -> float:
    """Scalar derivative ``dK/du`` for Rational Quadratic (0) and Matérn (1)."""
    ell2 = length_scale * length_scale
    if kind_id == 0:
        # Rational Quadratic
        denom = 2.0 * alpha * ell2
        base = 1.0 + u / denom
        return -scale * (alpha / denom) * (base ** (-alpha - 1.0))

    # Matérn
    r = math.sqrt(u) / length_scale if u > 0.0 else 0.0
    if nu_id == 0:
        if r > 1e-12:
            return -scale * math.exp(-r) / (2.0 * ell2 * r)
        return 0.0
    if nu_id == 1:
        return -scale * (1.5 / ell2) * math.exp(-_SQRT_3 * r)
    s5 = _SQRT_5 * r
    return -scale * (5.0 / (6.0 * ell2)) * (1.0 + s5) * math.exp(-s5)


@njit(inline="always")
def _radial_pair_weights(
    kind_id: int,
    scale: float,
    length_scale: float,
    alpha: float,
    nu_id: int,
    a_b: float,
    b_ij: float,
    c_ij: float,
    kr_s: float,
    kx_s: float,
    gl_t: np.ndarray,
    gl_wt: np.ndarray,
) -> tuple[float, float]:
    """Compute accurate 1D radial IG weights ``(w0, w1)`` for RQ (0) and Matérn (1).

    Uses exact analytic variable substitutions (tangent for RQ, hyperbolic sinh for
    Matérn) to remove cusps, singularities (Matérn nu=0.5), and narrow stiff peaks,
    combined with the Fundamental Theorem of Calculus ``w1 = (k_x - k_r)/a + t* w0``
    so completeness holds to machine precision.
    """
    n_gl = gl_t.shape[0]
    ell2 = length_scale * length_scale

    # Tiny chord length away from any SV cusp: direct GL avoids (k_x - k_r)/a cancellation
    if a_b < 1e-7 * ell2 and c_ij > 1e-10 * ell2:
        acc0 = 0.0
        acc1 = 0.0
        for q in range(n_gl):
            t = gl_t[q]
            wt = gl_wt[q]
            u = max(a_b * t * t + b_ij * t + c_ij, 0.0)
            gp = _radial_deriv_scalar(kind_id, scale, length_scale, alpha, nu_id, u)
            tw = 2.0 * wt * gp
            acc0 += tw
            acc1 += tw * t
        return acc0, acc1

    t_star = -b_ij / (2.0 * a_b)
    kappa = max(c_ij - (b_ij * b_ij) / (4.0 * a_b), 0.0)
    dk = kx_s - kr_s

    # Chord passes directly through SV (v_perp == 0): exact closed form!
    tol_k = 1e-28 * max(a_b, max(ell2, c_ij))
    if kappa <= tol_k:
        if kind_id == 1 and nu_id == 0 and c_ij <= tol_k:
            dk = scale * math.expm1(-math.sqrt(a_b) / length_scale)
        return 0.0, dk / a_b

    if kind_id == 0:
        # Rational Quadratic: u(t) = a(t - t*)^2 + kappa, substitute t - t* = s * tan(theta)
        drq = 2.0 * alpha * ell2
        s = math.sqrt((kappa + drq) / a_b)
        th0 = math.atan(-t_star / s)
        th1 = math.atan((1.0 - t_star) / s)
        if th0 <= 0.0 and 0.0 <= th1:
            th_peak = 0.0
        elif th0 > 0.0:
            th_peak = th0
        else:
            th_peak = th1
        cos_cut = math.cos(th_peak) * math.exp(-22.5 / alpha)
        if cos_cut < 1.0:
            th_max = math.acos(max(cos_cut, 0.0))
            lo = max(th0, -th_max)
            hi = min(th1, th_max)
        else:
            lo = th0
            hi = th1
        if hi <= lo:
            w0 = 0.0
        else:
            pref = -2.0 * scale * (alpha / drq) * ((1.0 + kappa / drq) ** (-alpha - 1.0)) * s
            two_a = 2.0 * alpha
            acc = 0.0
            if lo < 0.0 and hi > 0.0:
                span1 = -lo
                for q in range(n_gl):
                    th = lo + span1 * gl_t[q]
                    acc += span1 * gl_wt[q] * (math.cos(th) ** two_a)
                span2 = hi
                for q in range(n_gl):
                    th = span2 * gl_t[q]
                    acc += span2 * gl_wt[q] * (math.cos(th) ** two_a)
            else:
                span = hi - lo
                for q in range(n_gl):
                    th = lo + span * gl_t[q]
                    acc += span * gl_wt[q] * (math.cos(th) ** two_a)
            w0 = pref * acc
        w1 = dk / a_b + t_star * w0
        return w0, w1

    # Matérn (nu in {0.5, 1.5, 2.5}): substitute t - t* = sqrt(kappa/a) * sinh(theta)
    s = math.sqrt(kappa / a_b)
    r0 = math.sqrt(kappa) / length_scale
    th0 = math.asinh(-t_star / s)
    th1 = math.asinh((1.0 - t_star) / s)
    if nu_id == 0:
        beta = 1.0
    elif nu_id == 1:
        beta = _SQRT_3
    else:
        beta = _SQRT_5

    if th0 <= 0.0 and 0.0 <= th1:
        th_peak = 0.0
    elif th0 > 0.0:
        th_peak = th0
    else:
        th_peak = th1

    c_cut = math.cosh(th_peak) + 45.0 / (beta * r0)
    th_max = math.acosh(c_cut)
    lo = max(th0, -th_max)
    hi = min(th1, th_max)
    if hi <= lo:
        w0 = 0.0
    else:
        if nu_id == 0:
            pref = -scale / (length_scale * math.sqrt(a_b))
        elif nu_id == 1:
            pref = -scale * (3.0 / ell2) * s
        else:
            pref = -scale * (5.0 / (3.0 * ell2)) * s

        acc = 0.0
        n_segs = 2 if (lo < 0.0 and hi > 0.0) else 1
        for seg in range(n_segs):
            if n_segs == 2:
                sa = lo if seg == 0 else 0.0
                sb = 0.0 if seg == 0 else hi
            else:
                sa = lo
                sb = hi
            span = sb - sa
            for q in range(n_gl):
                th = sa + span * gl_t[q]
                ch = math.cosh(th)
                r = r0 * ch
                if nu_id == 0:
                    val = math.exp(-r)
                elif nu_id == 1:
                    val = math.exp(-beta * r) * ch
                else:
                    br = beta * r
                    val = (1.0 + br) * math.exp(-br) * ch
                acc += span * gl_wt[q] * val
        w0 = pref * acc

    w1 = dk / a_b + t_star * w0
    return w0, w1


@njit(parallel=True, cache=True)
def _radial_gl_weights_batch_parallel(
    kind_id: int,
    scale: float,
    length_scale: float,
    alpha: float,
    nu_id: int,
    a_vec: np.ndarray,
    b_mat: np.ndarray,
    c_mat: np.ndarray,
    k_r: np.ndarray,
    k_x: np.ndarray,
    dc: np.ndarray,
    gl_t: np.ndarray,
    gl_wt: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Register-fused radial IG weights ``(w0[B, n_sv], w1_dc[B, C])``."""
    n_b, n_sv = b_mat.shape
    n_out = dc.shape[0]
    w0 = np.empty((n_b, n_sv), dtype=b_mat.dtype)
    w1_dc = np.zeros((n_b, n_out), dtype=np.float64)

    for b in prange(n_b):
        a_b = float(a_vec[b])
        if a_b <= 1e-24:
            for j in range(n_sv):
                w0[b, j] = 0.0
            continue
        for j in range(n_sv):
            w0_ij, w1_ij = _radial_pair_weights(
                kind_id,
                scale,
                length_scale,
                alpha,
                nu_id,
                a_b,
                float(b_mat[b, j]),
                float(c_mat[b, j]),
                float(k_r[b, j]),
                float(k_x[b, j]),
                gl_t,
                gl_wt,
            )
            w0[b, j] = w0_ij
            for c in range(n_out):
                w1_dc[b, c] += w1_ij * dc[c, j]
    return w0, w1_dc


@njit(parallel=True, cache=True)
def _radial_gl_weights_sv_parallel(
    kind_id: int,
    scale: float,
    length_scale: float,
    alpha: float,
    nu_id: int,
    a_vec: np.ndarray,
    b_mat: np.ndarray,
    c_mat: np.ndarray,
    k_r: np.ndarray,
    k_x: np.ndarray,
    gl_t: np.ndarray,
    gl_wt: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Parallel-over-SVs register-fused radial IG weights for small batches ``(B < 16)``."""
    n_b, n_sv = b_mat.shape
    w0 = np.empty((n_b, n_sv), dtype=b_mat.dtype)
    w1 = np.empty((n_b, n_sv), dtype=np.float64)

    for b in range(n_b):
        a_b = float(a_vec[b])
        if a_b <= 1e-24:
            for j in prange(n_sv):
                w0[b, j] = 0.0
                w1[b, j] = 0.0
            continue
        for j in prange(n_sv):
            w0_ij, w1_ij = _radial_pair_weights(
                kind_id,
                scale,
                length_scale,
                alpha,
                nu_id,
                a_b,
                float(b_mat[b, j]),
                float(c_mat[b, j]),
                float(k_r[b, j]),
                float(k_x[b, j]),
                gl_t,
                gl_wt,
            )
            w0[b, j] = w0_ij
            w1[b, j] = w1_ij
    return w0, w1


def radial_gl_weights_numba(
    kind: str,
    scale: float,
    length_scale: float,
    alpha: float,
    nu: float,
    a_vec: np.ndarray,
    b_mat: np.ndarray,
    c_mat: np.ndarray,
    k_r: np.ndarray,
    k_x: np.ndarray,
    dc: np.ndarray,
    gl_t: np.ndarray,
    gl_wt: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute RQ/Matérn IG weights ``(w0[B, n_sv], w1_dc[B, C])`` via parallel Numba."""
    kind_id = 0 if kind == "rational_quadratic" else 1
    if nu == 0.5:
        nu_id = 0
    elif nu == 1.5:
        nu_id = 1
    else:
        nu_id = 2
    if b_mat.shape[0] >= 16:
        return _radial_gl_weights_batch_parallel(
            kind_id, scale, length_scale, alpha, nu_id, a_vec, b_mat, c_mat, k_r, k_x, dc, gl_t, gl_wt
        )
    w0, w1 = _radial_gl_weights_sv_parallel(
        kind_id, scale, length_scale, alpha, nu_id, a_vec, b_mat, c_mat, k_r, k_x, gl_t, gl_wt
    )
    return w0, w1 @ dc.T


@njit(inline="always")
def _laplacian_ig_one_sv(
    gamma: float,
    scale: float,
    xb: np.ndarray,
    rb: np.ndarray,
    delta: np.ndarray,
    sv_i: np.ndarray,
    w_vec: np.ndarray,
    dc_col: np.ndarray,
    knot_t: np.ndarray,
    knot_j: np.ndarray,
    sgn0_arr: np.ndarray,
    crossed: np.ndarray,
    prefix_before: np.ndarray,
    attr_b: np.ndarray,
) -> tuple[float, float]:
    """Exact ``O(D log D)`` knot-sweep Laplacian IG contribution of one support vector."""
    n_feat = xb.shape[0]
    n_out = dc_col.shape[0]
    u_x = 0.0
    u_r = 0.0
    slope = 0.0
    n_k = 0

    for j in range(n_feat):
        wj = w_vec[j]
        sv_j = float(sv_i[j])
        diff_x = float(xb[j]) - sv_j
        diff_r = float(rb[j]) - sv_j
        u_x += wj * abs(diff_x)
        u_r += wj * abs(diff_r)

        dj = delta[j]
        crossed[j] = 0
        if diff_r > 0.0 or (diff_r == 0.0 and dj > 0.0):
            s0 = 1.0
        elif diff_r < 0.0 or (diff_r == 0.0 and dj < 0.0):
            s0 = -1.0
        else:
            s0 = 0.0
        sgn0_arr[j] = s0
        slope += wj * s0 * dj

        if abs(dj) > 1e-15:
            tj = -diff_r / dj
            if tj > 0.0 and tj < 1.0:
                knot_t[n_k] = tj
                knot_j[n_k] = j
                crossed[j] = 1
                n_k += 1

    k_x = scale * math.exp(-gamma * u_x)
    k_r = scale * math.exp(-gamma * u_r)

    if n_k > 1:
        order = np.argsort(knot_t[:n_k])
    else:
        order = np.empty(n_k, dtype=np.int64)
        if n_k == 1:
            order[0] = 0

    t_prev = 0.0
    d1_cur = u_r
    i_cum = 0.0

    for idx in range(n_k):
        pos = order[idx]
        t_cur = knot_t[pos]
        j_cur = knot_j[pos]
        dt = t_cur - t_prev
        if dt > 1e-15:
            p1 = _phi1_scalar(gamma * slope * dt)
            i_cum += dt * math.exp(-gamma * d1_cur) * p1
            d1_cur = max(d1_cur + slope * dt, 0.0)
            t_prev = t_cur
        prefix_before[j_cur] = i_cum
        slope += 2.0 * w_vec[j_cur] * abs(delta[j_cur])

    dt_end = 1.0 - t_prev
    if dt_end > 1e-15:
        p1 = _phi1_scalar(gamma * slope * dt_end)
        i_cum += dt_end * math.exp(-gamma * d1_cur) * p1

    i_total = i_cum
    neg_sg = -scale * gamma

    for j in range(n_feat):
        dj = delta[j]
        if abs(dj) <= 1e-15:
            continue
        if crossed[j] != 0:
            sgn_d = 1.0 if dj > 0.0 else -1.0
            feat_int = sgn_d * (i_total - 2.0 * prefix_before[j])
        else:
            feat_int = sgn0_arr[j] * i_total
        contrib = neg_sg * w_vec[j] * dj * feat_int
        for c in range(n_out):
            attr_b[c, j] += dc_col[c] * contrib

    return k_x, k_r


@njit(parallel=True, cache=True)
def _laplacian_ig_batch_parallel(
    gamma: float,
    scale: float,
    sv: np.ndarray,
    dc: np.ndarray,
    intercept: np.ndarray,
    w_vec: np.ndarray,
    z_x: np.ndarray,
    z_r: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Parallel-over-batch ``O(D log D)`` exact Laplacian Integrated Gradients."""
    n_b, n_feat = z_x.shape
    n_sv = sv.shape[0]
    n_out = dc.shape[0]

    attr = np.zeros((n_b, n_out, n_feat), dtype=np.float64)
    f_x = np.empty((n_b, n_out), dtype=np.float64)
    f_r = np.empty((n_b, n_out), dtype=np.float64)

    for b in prange(n_b):
        for c in range(n_out):
            f_x[b, c] = intercept[c]
            f_r[b, c] = intercept[c]
        xb = z_x[b]
        rb = z_r[b]
        delta = np.empty(n_feat, dtype=np.float64)
        any_nz = False
        for j in range(n_feat):
            dj = xb[j] - rb[j]
            delta[j] = dj
            if abs(dj) > 1e-15:
                any_nz = True

        if not any_nz:
            for i in range(n_sv):
                u_x = 0.0
                for j in range(n_feat):
                    u_x += w_vec[j] * abs(xb[j] - sv[i, j])
                k_val = scale * math.exp(-gamma * u_x)
                for c in range(n_out):
                    f_x[b, c] += dc[c, i] * k_val
                    f_r[b, c] += dc[c, i] * k_val
            continue

        knot_t = np.empty(n_feat, dtype=np.float64)
        knot_j = np.empty(n_feat, dtype=np.int64)
        sgn0_arr = np.empty(n_feat, dtype=np.float64)
        crossed = np.empty(n_feat, dtype=np.uint8)
        prefix_before = np.empty(n_feat, dtype=np.float64)
        dc_col = np.empty(n_out, dtype=np.float64)

        for i in range(n_sv):
            for c in range(n_out):
                dc_col[c] = dc[c, i]
            k_x, k_r = _laplacian_ig_one_sv(
                gamma,
                scale,
                xb,
                rb,
                delta,
                sv[i],
                w_vec,
                dc_col,
                knot_t,
                knot_j,
                sgn0_arr,
                crossed,
                prefix_before,
                attr[b],
            )
            for c in range(n_out):
                f_x[b, c] += dc_col[c] * k_x
                f_r[b, c] += dc_col[c] * k_r
    return attr, f_x, f_r


@njit(parallel=True, cache=True)
def _laplacian_ig_sv_chunk_parallel(
    gamma: float,
    scale: float,
    sv: np.ndarray,
    dc: np.ndarray,
    intercept: np.ndarray,
    w_vec: np.ndarray,
    z_x: np.ndarray,
    z_r: np.ndarray,
    n_chunks: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Parallel-over-SV-chunks ``O(D log D)`` Laplacian IG for small batches ``(B < 16)``."""
    n_b, n_feat = z_x.shape
    n_sv = sv.shape[0]
    n_out = dc.shape[0]

    part_attr = np.zeros((n_chunks, n_b, n_out, n_feat), dtype=np.float64)
    part_fx = np.zeros((n_chunks, n_b, n_out), dtype=np.float64)
    part_fr = np.zeros((n_chunks, n_b, n_out), dtype=np.float64)
    chunk_sz = (n_sv + n_chunks - 1) // n_chunks

    for ch in prange(n_chunks):
        i_start = ch * chunk_sz
        i_end = min(i_start + chunk_sz, n_sv)
        if i_start >= i_end:
            continue

        knot_t = np.empty(n_feat, dtype=np.float64)
        knot_j = np.empty(n_feat, dtype=np.int64)
        sgn0_arr = np.empty(n_feat, dtype=np.float64)
        crossed = np.empty(n_feat, dtype=np.uint8)
        prefix_before = np.empty(n_feat, dtype=np.float64)
        delta = np.empty(n_feat, dtype=np.float64)
        dc_col = np.empty(n_out, dtype=np.float64)

        for b in range(n_b):
            xb = z_x[b]
            rb = z_r[b]
            any_nz = False
            for j in range(n_feat):
                dj = xb[j] - rb[j]
                delta[j] = dj
                if abs(dj) > 1e-15:
                    any_nz = True

            if not any_nz:
                for i in range(i_start, i_end):
                    u_x = 0.0
                    for j in range(n_feat):
                        u_x += w_vec[j] * abs(xb[j] - sv[i, j])
                    k_val = scale * math.exp(-gamma * u_x)
                    for c in range(n_out):
                        part_fx[ch, b, c] += dc[c, i] * k_val
                        part_fr[ch, b, c] += dc[c, i] * k_val
                continue

            for i in range(i_start, i_end):
                for c in range(n_out):
                    dc_col[c] = dc[c, i]
                k_x, k_r = _laplacian_ig_one_sv(
                    gamma,
                    scale,
                    xb,
                    rb,
                    delta,
                    sv[i],
                    w_vec,
                    dc_col,
                    knot_t,
                    knot_j,
                    sgn0_arr,
                    crossed,
                    prefix_before,
                    part_attr[ch, b],
                )
                for c in range(n_out):
                    part_fx[ch, b, c] += dc_col[c] * k_x
                    part_fr[ch, b, c] += dc_col[c] * k_r

    attr = np.zeros((n_b, n_out, n_feat), dtype=np.float64)
    f_x = np.empty((n_b, n_out), dtype=np.float64)
    f_r = np.empty((n_b, n_out), dtype=np.float64)
    for b in range(n_b):
        for c in range(n_out):
            sx = intercept[c]
            sr = intercept[c]
            for ch in range(n_chunks):
                sx += part_fx[ch, b, c]
                sr += part_fr[ch, b, c]
                for j in range(n_feat):
                    attr[b, c, j] += part_attr[ch, b, c, j]
            f_x[b, c] = sx
            f_r[b, c] = sr
    return attr, f_x, f_r


def laplacian_ig_batch_numba(
    gamma: float,
    scale: float,
    sv: np.ndarray,
    dc: np.ndarray,
    intercept: np.ndarray,
    w_vec: np.ndarray,
    z_x: np.ndarray,
    z_r: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact Laplacian IG for a batch using parallel Numba ``O(D log D)`` knot sweep."""
    if z_x.shape[0] >= 16 or sv.shape[0] < 128:
        return _laplacian_ig_batch_parallel(gamma, scale, sv, dc, intercept, w_vec, z_x, z_r)
    n_chunks = min(16, max(1, sv.shape[0] // 64))
    return _laplacian_ig_sv_chunk_parallel(
        gamma, scale, sv, dc, intercept, w_vec, z_x, z_r, n_chunks
    )


@njit(parallel=True, cache=True)
def _laplacian_deeplift_batch_parallel(
    gamma: float,
    scale: float,
    sv: np.ndarray,
    dc: np.ndarray,
    intercept: np.ndarray,
    w_vec: np.ndarray,
    z_x: np.ndarray,
    z_r: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Zero-3D-tensor parallel Laplacian DeepLIFT."""
    n_b, n_feat = z_x.shape
    n_sv = sv.shape[0]
    n_out = dc.shape[0]

    attr = np.zeros((n_b, n_out, n_feat), dtype=np.float64)
    f_x = np.empty((n_b, n_out), dtype=np.float64)
    f_r = np.empty((n_b, n_out), dtype=np.float64)

    for b in prange(n_b):
        for c in range(n_out):
            f_x[b, c] = intercept[c]
            f_r[b, c] = intercept[c]
        xb = z_x[b]
        rb = z_r[b]
        for i in range(n_sv):
            u_x = 0.0
            u_r = 0.0
            for j in range(n_feat):
                wj = w_vec[j]
                sv_j = sv[i, j]
                u_x += wj * abs(xb[j] - sv_j)
                u_r += wj * abs(rb[j] - sv_j)
            k_x = scale * math.exp(-gamma * u_x)
            k_r = scale * math.exp(-gamma * u_r)
            for c in range(n_out):
                f_x[b, c] += dc[c, i] * k_x
                f_r[b, c] += dc[c, i] * k_r
            du = u_x - u_r
            if abs(du) > 1e-12:
                mult = (k_x - k_r) / du
            else:
                mult = -scale * gamma * math.exp(-0.5 * gamma * (u_x + u_r))
            for j in range(n_feat):
                sv_j = sv[i, j]
                dh = w_vec[j] * (abs(xb[j] - sv_j) - abs(rb[j] - sv_j))
                if dh != 0.0:
                    m_dh = mult * dh
                    for c in range(n_out):
                        attr[b, c, j] += dc[c, i] * m_dh
    return attr, f_x, f_r


@njit(parallel=True, cache=True)
def _laplacian_deeplift_sv_chunk_parallel(
    gamma: float,
    scale: float,
    sv: np.ndarray,
    dc: np.ndarray,
    intercept: np.ndarray,
    w_vec: np.ndarray,
    z_x: np.ndarray,
    z_r: np.ndarray,
    n_chunks: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Parallel-over-SV-chunks Laplacian DeepLIFT for small batches ``(B < 16)``."""
    n_b, n_feat = z_x.shape
    n_sv = sv.shape[0]
    n_out = dc.shape[0]

    part_attr = np.zeros((n_chunks, n_b, n_out, n_feat), dtype=np.float64)
    part_fx = np.zeros((n_chunks, n_b, n_out), dtype=np.float64)
    part_fr = np.zeros((n_chunks, n_b, n_out), dtype=np.float64)
    chunk_sz = (n_sv + n_chunks - 1) // n_chunks

    for ch in prange(n_chunks):
        i_start = ch * chunk_sz
        i_end = min(i_start + chunk_sz, n_sv)
        if i_start >= i_end:
            continue

        for b in range(n_b):
            xb = z_x[b]
            rb = z_r[b]
            for i in range(i_start, i_end):
                u_x = 0.0
                u_r = 0.0
                for j in range(n_feat):
                    wj = w_vec[j]
                    sv_j = sv[i, j]
                    u_x += wj * abs(xb[j] - sv_j)
                    u_r += wj * abs(rb[j] - sv_j)
                k_x = scale * math.exp(-gamma * u_x)
                k_r = scale * math.exp(-gamma * u_r)
                for c in range(n_out):
                    part_fx[ch, b, c] += dc[c, i] * k_x
                    part_fr[ch, b, c] += dc[c, i] * k_r
                du = u_x - u_r
                if abs(du) > 1e-12:
                    mult = (k_x - k_r) / du
                else:
                    mult = -scale * gamma * math.exp(-0.5 * gamma * (u_x + u_r))
                for j in range(n_feat):
                    sv_j = sv[i, j]
                    dh = w_vec[j] * (abs(xb[j] - sv_j) - abs(rb[j] - sv_j))
                    if dh != 0.0:
                        m_dh = mult * dh
                        for c in range(n_out):
                            part_attr[ch, b, c, j] += dc[c, i] * m_dh

    attr = np.zeros((n_b, n_out, n_feat), dtype=np.float64)
    f_x = np.empty((n_b, n_out), dtype=np.float64)
    f_r = np.empty((n_b, n_out), dtype=np.float64)
    for b in range(n_b):
        for c in range(n_out):
            sx = intercept[c]
            sr = intercept[c]
            for ch in range(n_chunks):
                sx += part_fx[ch, b, c]
                sr += part_fr[ch, b, c]
                for j in range(n_feat):
                    attr[b, c, j] += part_attr[ch, b, c, j]
            f_x[b, c] = sx
            f_r[b, c] = sr
    return attr, f_x, f_r


def laplacian_deeplift_batch_numba(
    gamma: float,
    scale: float,
    sv: np.ndarray,
    dc: np.ndarray,
    intercept: np.ndarray,
    w_vec: np.ndarray,
    z_x: np.ndarray,
    z_r: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact Laplacian DeepLIFT for a batch without materializing 3D tensors."""
    if z_x.shape[0] >= 16 or sv.shape[0] < 128:
        return _laplacian_deeplift_batch_parallel(gamma, scale, sv, dc, intercept, w_vec, z_x, z_r)
    n_chunks = min(16, max(1, sv.shape[0] // 64))
    return _laplacian_deeplift_sv_chunk_parallel(
        gamma, scale, sv, dc, intercept, w_vec, z_x, z_r, n_chunks
    )


@njit(parallel=True, cache=True)
def laplacian_kernel_at_points_numba(
    gamma: float,
    scale: float,
    sv: np.ndarray,
    w_vec: np.ndarray,
    z_pts: np.ndarray,
) -> np.ndarray:
    """Evaluate Laplacian kernel matrix ``K[B, n_sv]`` without 3D tensor allocation."""
    n_b, n_feat = z_pts.shape
    n_sv = sv.shape[0]
    k_mat = np.empty((n_b, n_sv), dtype=np.float64)
    for b in prange(n_b):
        xb = z_pts[b]
        for i in range(n_sv):
            u = 0.0
            for j in range(n_feat):
                u += w_vec[j] * abs(xb[j] - sv[i, j])
            k_mat[b, i] = scale * math.exp(-gamma * u)
    return k_mat


@njit(parallel=True, cache=True)
def laplacian_grad_accum_numba(
    gamma: float,
    sv: np.ndarray,
    w_vec: np.ndarray,
    z_pts: np.ndarray,
    delta: np.ndarray,
    sv_weights: np.ndarray,
    attr_out: np.ndarray,
) -> None:
    """Accumulate weighted Laplacian gradients ``attr[B, C, D]`` at points ``z_pts[B, D]``.

    ``sv_weights[B, C, n_sv]`` holds ``w_q * (J_t @ dc)[b, c, i] * k_t[b, i]``.
    """
    n_b, n_feat = z_pts.shape
    n_out = sv_weights.shape[1]
    n_sv = sv.shape[0]
    for b in prange(n_b):
        xb = z_pts[b]
        db = delta[b]
        for i in range(n_sv):
            sv_i = sv[i]
            for j in range(n_feat):
                dj = db[j]
                if dj == 0.0:
                    continue
                diff = xb[j] - sv_i[j]
                if diff > 0.0:
                    sgn = 1.0
                elif diff < 0.0:
                    sgn = -1.0
                else:
                    sgn = 0.0
                if sgn != 0.0:
                    fac = -gamma * w_vec[j] * sgn * dj
                    for c in range(n_out):
                        attr_out[b, c, j] += sv_weights[b, c, i] * fac


@njit(inline="always")
def _next_u64(state: np.uint64) -> tuple[np.uint64, np.uint64]:
    """SplitMix64 step returning ``(new_state, random_u64)``."""
    state = state + np.uint64(0x9E3779B97F4A7C15)
    z = state
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return state, z ^ (z >> np.uint64(31))


@njit(parallel=True, cache=True)
def dinuc_shuffle_numba(
    codes: np.ndarray,
    alphabet_size: int,
    n_shuffles: int,
    seeds: np.ndarray,
) -> np.ndarray:
    """Parallel Altschul–Erickson dinucleotide shuffle for arbitrary discrete alphabets."""
    n_q, seq_len = codes.shape
    out = np.empty((n_q, n_shuffles, seq_len), dtype=np.uint8)
    if seq_len <= 2:
        for i in prange(n_q):
            for s in range(n_shuffles):
                for t in range(seq_len):
                    out[i, s, t] = codes[i, t]
        return out

    for i in prange(n_q):
        seq = codes[i]
        edges = np.empty((alphabet_size, seq_len), dtype=np.uint8)
        edge_cnt = np.zeros(alphabet_size, dtype=np.int32)
        for t in range(seq_len - 1):
            u = int(seq[t])
            v = seq[t + 1]
            edges[u, edge_cnt[u]] = v
            edge_cnt[u] += 1

        start = int(seq[0])
        root = int(seq[seq_len - 1])
        active = np.empty(alphabet_size, dtype=np.int32)
        n_active = 0
        is_active = np.zeros(alphabet_size, dtype=np.uint8)
        for u in range(alphabet_size):
            if u != root and edge_cnt[u] > 0:
                active[n_active] = u
                is_active[u] = 1
                n_active += 1

        state = np.uint64(seeds[i])
        last_v = np.zeros(alphabet_size, dtype=np.int32)
        in_tree = np.zeros(alphabet_size, dtype=np.uint8)
        adj = np.empty((alphabet_size, seq_len), dtype=np.uint8)
        pos = np.empty(alphabet_size, dtype=np.int32)

        for s in range(n_shuffles):
            # Sample a uniform random spanning arborescence rooted at `root`
            # via Wilson's loop-erased random walk (exact in polynomial time
            # for any alphabet size, including 20-aa proteins).
            if n_active > 0:
                for u in range(alphabet_size):
                    in_tree[u] = 0
                in_tree[root] = 1
                for a_idx in range(n_active):
                    u = active[a_idx]
                    if in_tree[u] != 0:
                        continue
                    cur = u
                    while in_tree[cur] == 0:
                        cnt = edge_cnt[cur]
                        state, rv = _next_u64(state)
                        nxt = int(edges[cur, int(rv % np.uint64(cnt))])
                        last_v[cur] = nxt
                        cur = nxt
                    cur = u
                    while in_tree[cur] == 0:
                        in_tree[cur] = 1
                        cur = last_v[cur]

            for u in range(alphabet_size):
                cnt = edge_cnt[u]
                if cnt == 0:
                    continue
                if is_active[u] != 0:
                    lv = np.uint8(last_v[u])
                    removed = False
                    write_idx = 0
                    for k in range(cnt):
                        val = edges[u, k]
                        if (not removed) and val == lv:
                            removed = True
                        else:
                            adj[u, write_idx] = val
                            write_idx += 1
                    # Fisher-Yates shuffle on adj[u, 0 : cnt - 1]
                    for k in range(cnt - 2, 0, -1):
                        state, rv = _next_u64(state)
                        j_sw = int(rv % np.uint64(k + 1))
                        tmp = adj[u, k]
                        adj[u, k] = adj[u, j_sw]
                        adj[u, j_sw] = tmp
                    adj[u, cnt - 1] = lv
                else:
                    for k in range(cnt):
                        adj[u, k] = edges[u, k]
                    for k in range(cnt - 1, 0, -1):
                        state, rv = _next_u64(state)
                        j_sw = int(rv % np.uint64(k + 1))
                        tmp = adj[u, k]
                        adj[u, k] = adj[u, j_sw]
                        adj[u, j_sw] = tmp
                pos[u] = 0

            cur = start
            out[i, s, 0] = np.uint8(cur)
            for t in range(1, seq_len):
                nxt = int(adj[cur, pos[cur]])
                pos[cur] += 1
                out[i, s, t] = np.uint8(nxt)
                cur = nxt

    return out


@njit(inline="always")
def _product_shapley_one_sv(
    is_l1: int,
    gamma: float,
    scale: float,
    xb: np.ndarray,
    rb: np.ndarray,
    sv_i: np.ndarray,
    w_vec: np.ndarray,
    dc_col: np.ndarray,
    gl_t: np.ndarray,
    gl_wt: np.ndarray,
    a_t: np.ndarray,
    b_t: np.ndarray,
    diff_ab: np.ndarray,
    active_idx: np.ndarray,
    g_arr: np.ndarray,
    sv_phi: np.ndarray,
    attr_b: np.ndarray,
) -> tuple[float, float]:
    """Exact interventional Shapley contribution of one SV for RBF / Laplacian product kernels."""
    n_feat = xb.shape[0]
    n_out = dc_col.shape[0]
    n_gl = gl_t.shape[0]

    sum_u = 0.0
    sum_v = 0.0
    sum_m = 0.0
    n_act = 0

    for j in range(n_feat):
        gw = gamma * w_vec[j]
        sv_j = float(sv_i[j])
        dx = float(xb[j]) - sv_j
        dr = float(rb[j]) - sv_j
        if is_l1 == 0:
            uj = gw * dx * dx
            vj = gw * dr * dr
        else:
            uj = gw * abs(dx)
            vj = gw * abs(dr)
        sum_u += uj
        sum_v += vj
        mj = min(uj, vj)
        sum_m += mj
        if uj != vj:
            aj = math.exp(-(uj - mj))
            bj = math.exp(-(vj - mj))
            dab = aj - bj
            if dab != 0.0:
                a_t[n_act] = aj
                b_t[n_act] = bj
                diff_ab[n_act] = dab
                active_idx[n_act] = j
                sv_phi[n_act] = 0.0
                n_act += 1

    k_x = scale * math.exp(-sum_u)
    k_r = scale * math.exp(-sum_v)
    if n_act == 0:
        return k_x, k_r

    for q in range(n_gl):
        t = gl_t[q]
        wt = gl_wt[q]
        omt = 1.0 - t
        log_p = -sum_m
        for k in range(n_act):
            gk = omt * b_t[k] + t * a_t[k]
            g_arr[k] = gk
            log_p += math.log(gk)
        if log_p > -700.0:
            w_p = wt * scale * math.exp(log_p)
            for k in range(n_act):
                sv_phi[k] += (w_p * diff_ab[k]) / g_arr[k]
        else:
            wt_s = wt * scale
            for k in range(n_act):
                sv_phi[k] += wt_s * math.exp(log_p - math.log(g_arr[k])) * diff_ab[k]

    for k in range(n_act):
        j = active_idx[k]
        val = sv_phi[k]
        for c in range(n_out):
            attr_b[c, j] += dc_col[c] * val

    return k_x, k_r


@njit(parallel=True, cache=True)
def _product_shapley_batch_parallel(
    is_l1: int,
    gamma: float,
    scale: float,
    sv: np.ndarray,
    dc: np.ndarray,
    intercept: np.ndarray,
    w_vec: np.ndarray,
    z_x: np.ndarray,
    z_r: np.ndarray,
    gl_t: np.ndarray,
    gl_wt: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Parallel-over-batch exact interventional Shapley for RBF & Laplacian kernels."""
    n_b, n_feat = z_x.shape
    n_sv = sv.shape[0]
    n_out = dc.shape[0]

    attr = np.zeros((n_b, n_out, n_feat), dtype=np.float64)
    f_x = np.empty((n_b, n_out), dtype=np.float64)
    f_r = np.empty((n_b, n_out), dtype=np.float64)

    for b in prange(n_b):
        for c in range(n_out):
            f_x[b, c] = intercept[c]
            f_r[b, c] = intercept[c]
        xb = z_x[b]
        rb = z_r[b]

        a_t = np.empty(n_feat, dtype=np.float64)
        b_t = np.empty(n_feat, dtype=np.float64)
        diff_ab = np.empty(n_feat, dtype=np.float64)
        active_idx = np.empty(n_feat, dtype=np.int64)
        g_arr = np.empty(n_feat, dtype=np.float64)
        sv_phi = np.empty(n_feat, dtype=np.float64)
        dc_col = np.empty(n_out, dtype=np.float64)

        for i in range(n_sv):
            for c in range(n_out):
                dc_col[c] = dc[c, i]
            k_x, k_r = _product_shapley_one_sv(
                is_l1,
                gamma,
                scale,
                xb,
                rb,
                sv[i],
                w_vec,
                dc_col,
                gl_t,
                gl_wt,
                a_t,
                b_t,
                diff_ab,
                active_idx,
                g_arr,
                sv_phi,
                attr[b],
            )
            for c in range(n_out):
                f_x[b, c] += dc_col[c] * k_x
                f_r[b, c] += dc_col[c] * k_r
    return attr, f_x, f_r


@njit(parallel=True, cache=True)
def _product_shapley_sv_chunk_parallel(
    is_l1: int,
    gamma: float,
    scale: float,
    sv: np.ndarray,
    dc: np.ndarray,
    intercept: np.ndarray,
    w_vec: np.ndarray,
    z_x: np.ndarray,
    z_r: np.ndarray,
    gl_t: np.ndarray,
    gl_wt: np.ndarray,
    n_chunks: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Parallel-over-SV-chunks exact interventional Shapley for small batches ``(B < 16)``."""
    n_b, n_feat = z_x.shape
    n_sv = sv.shape[0]
    n_out = dc.shape[0]

    part_attr = np.zeros((n_chunks, n_b, n_out, n_feat), dtype=np.float64)
    part_fx = np.zeros((n_chunks, n_b, n_out), dtype=np.float64)
    part_fr = np.zeros((n_chunks, n_b, n_out), dtype=np.float64)
    chunk_sz = (n_sv + n_chunks - 1) // n_chunks

    for ch in prange(n_chunks):
        i_start = ch * chunk_sz
        i_end = min(i_start + chunk_sz, n_sv)
        if i_start >= i_end:
            continue

        a_t = np.empty(n_feat, dtype=np.float64)
        b_t = np.empty(n_feat, dtype=np.float64)
        diff_ab = np.empty(n_feat, dtype=np.float64)
        active_idx = np.empty(n_feat, dtype=np.int64)
        g_arr = np.empty(n_feat, dtype=np.float64)
        sv_phi = np.empty(n_feat, dtype=np.float64)
        dc_col = np.empty(n_out, dtype=np.float64)

        for b in range(n_b):
            xb = z_x[b]
            rb = z_r[b]
            for i in range(i_start, i_end):
                for c in range(n_out):
                    dc_col[c] = dc[c, i]
                k_x, k_r = _product_shapley_one_sv(
                    is_l1,
                    gamma,
                    scale,
                    xb,
                    rb,
                    sv[i],
                    w_vec,
                    dc_col,
                    gl_t,
                    gl_wt,
                    a_t,
                    b_t,
                    diff_ab,
                    active_idx,
                    g_arr,
                    sv_phi,
                    part_attr[ch, b],
                )
                for c in range(n_out):
                    part_fx[ch, b, c] += dc_col[c] * k_x
                    part_fr[ch, b, c] += dc_col[c] * k_r

    attr = np.zeros((n_b, n_out, n_feat), dtype=np.float64)
    f_x = np.empty((n_b, n_out), dtype=np.float64)
    f_r = np.empty((n_b, n_out), dtype=np.float64)
    for b in range(n_b):
        for c in range(n_out):
            sx = intercept[c]
            sr = intercept[c]
            for ch in range(n_chunks):
                sx += part_fx[ch, b, c]
                sr += part_fr[ch, b, c]
                for j in range(n_feat):
                    attr[b, c, j] += part_attr[ch, b, c, j]
            f_x[b, c] = sx
            f_r[b, c] = sr
    return attr, f_x, f_r


def product_shapley_batch_numba(
    is_l1: bool,
    gamma: float,
    scale: float,
    sv: np.ndarray,
    dc: np.ndarray,
    intercept: np.ndarray,
    w_vec: np.ndarray,
    z_x: np.ndarray,
    z_r: np.ndarray,
    gl_t: np.ndarray,
    gl_wt: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact interventional Shapley values for RBF / Laplacian kernels via Numba."""
    l1_flag = 1 if is_l1 else 0
    if z_x.shape[0] >= 16 or sv.shape[0] < 128:
        return _product_shapley_batch_parallel(
            l1_flag, gamma, scale, sv, dc, intercept, w_vec, z_x, z_r, gl_t, gl_wt
        )
    n_chunks = min(16, max(1, sv.shape[0] // 64))
    return _product_shapley_sv_chunk_parallel(
        l1_flag, gamma, scale, sv, dc, intercept, w_vec, z_x, z_r, gl_t, gl_wt, n_chunks
    )


@njit(parallel=True, cache=True)
def _poly_shapley_batch_parallel(
    gamma: float,
    coef0: float,
    degree: int,
    scale: float,
    sv: np.ndarray,
    dc: np.ndarray,
    intercept: np.ndarray,
    z_x: np.ndarray,
    z_r: np.ndarray,
    gl_t: np.ndarray,
    gl_wt: np.ndarray,
    c_bern: np.ndarray,
    binom: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact interventional Shapley for arbitrary-degree polynomial kernels (degree >= 2)."""
    n_b, n_feat = z_x.shape
    n_sv = sv.shape[0]
    n_out = dc.shape[0]
    n_gl = gl_t.shape[0]

    attr = np.zeros((n_b, n_out, n_feat), dtype=np.float64)
    f_x = np.empty((n_b, n_out), dtype=np.float64)
    f_r = np.empty((n_b, n_out), dtype=np.float64)

    for b in prange(n_b):
        for c in range(n_out):
            f_x[b, c] = intercept[c]
            f_r[b, c] = intercept[c]
        xb = z_x[b]
        rb = z_r[b]

        delta = np.empty(n_feat, dtype=np.float64)
        s_pow = np.empty(degree, dtype=np.float64)
        kap = np.empty(degree, dtype=np.float64)
        mom = np.empty(degree, dtype=np.float64)
        dc_col = np.empty(n_out, dtype=np.float64)

        for i in range(n_sv):
            for c in range(n_out):
                dc_col[c] = dc[c, i]
            dot_x = 0.0
            dot_r = 0.0
            for m in range(1, degree):
                s_pow[m] = 0.0
            for j in range(n_feat):
                sv_j = float(sv[i, j])
                xb_j = float(xb[j])
                rb_j = float(rb[j])
                dot_x += xb_j * sv_j
                dot_r += rb_j * sv_j
                dj = gamma * (xb_j - rb_j) * sv_j
                delta[j] = dj
                p_val = dj
                for m in range(1, degree):
                    s_pow[m] += p_val
                    p_val *= dj

            zx_i = gamma * dot_x + coef0
            zr_i = gamma * dot_r + coef0
            k_x = scale * (zx_i**degree)
            k_r = scale * (zr_i**degree)
            for c in range(n_out):
                f_x[b, c] += dc_col[c] * k_x
                f_r[b, c] += dc_col[c] * k_r

            for j in range(n_feat):
                dj = delta[j]
                if dj == 0.0:
                    continue
                phi_j = 0.0
                for q in range(n_gl):
                    t = gl_t[q]
                    wt = gl_wt[q]
                    kap[1] = zr_i + t * (s_pow[1] - dj)
                    dj_pow = dj
                    for m in range(2, degree):
                        dj_pow *= dj
                        kap[m] = c_bern[q, m - 1] * (s_pow[m] - dj_pow)
                    mom[0] = 1.0
                    for k in range(1, degree):
                        acc = 0.0
                        for m in range(1, k + 1):
                            acc += binom[k - 1, m - 1] * kap[m] * mom[k - m]
                        mom[k] = acc
                    val = 0.0
                    dj_p = 1.0
                    for m in range(1, degree + 1):
                        dj_p *= dj
                        val += binom[degree, m] * dj_p * mom[degree - m]
                    phi_j += wt * val
                contrib = scale * phi_j
                for c in range(n_out):
                    attr[b, c, j] += dc_col[c] * contrib
    return attr, f_x, f_r


def poly_shapley_batch_numba(
    gamma: float,
    coef0: float,
    degree: int,
    scale: float,
    sv: np.ndarray,
    dc: np.ndarray,
    intercept: np.ndarray,
    z_x: np.ndarray,
    z_r: np.ndarray,
    gl_t: np.ndarray,
    gl_wt: np.ndarray,
    c_bern: np.ndarray,
    binom: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact interventional Shapley values for arbitrary-degree polynomial kernels."""
    return _poly_shapley_batch_parallel(
        gamma, coef0, degree, scale, sv, dc, intercept, z_x, z_r, gl_t, gl_wt, c_bern, binom
    )
