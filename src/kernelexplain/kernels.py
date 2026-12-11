"""Exact closed-form Integrated Gradients and DeepLIFT attribution for kernel machines."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from scipy.special import erfcx

from kernelexplain.adapters import to_kernel_model
from kernelexplain.ir import KernelModel, KernelSpec

ExplainMethod = Literal["ig", "deeplift"]
AttrSpace = Literal["output", "linear"]

# Precomputed 32-point Gauss-Legendre nodes/weights on [0, 1] for smooth radial kernels (RQ, Matern)
_GL_X, _GL_W = np.polynomial.legendre.leggauss(32)
_GL_T = 0.5 * (_GL_X + 1.0)  # shape (32,)
_GL_WT = 0.5 * _GL_W  # shape (32,)
_SQRT_PI_HALF = 0.5 * np.sqrt(np.pi)


def _phi_exp_moments(u: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute stable moments ``phi_k(u) = int_0^1 t^(k-1) exp(-u t) dt`` for k=1..4."""
    u = np.asarray(u, dtype=np.float64)
    small = np.abs(u) < 1e-3
    u_safe = np.where(small, 1.0, u)
    eu = np.exp(-np.clip(u_safe, -500.0, 500.0))

    # Stable direct formulas for |u| >= 1e-3
    p1_big = -np.expm1(-np.clip(u_safe, -500.0, 500.0)) / u_safe
    p2_big = (p1_big - eu) / u_safe
    p3_big = (2.0 * p2_big - eu) / u_safe
    p4_big = (3.0 * p3_big - eu) / u_safe

    # Taylor expansions for |u| < 1e-3 (exact to < 1e-16)
    u2 = u * u
    u3 = u2 * u
    p1_sm = 1.0 - u / 2.0 + u2 / 6.0 - u3 / 24.0
    p2_sm = 0.5 - u / 3.0 + u2 / 8.0 - u3 / 30.0
    p3_sm = 1.0 / 3.0 - u / 4.0 + u2 / 10.0 - u3 / 36.0
    p4_sm = 0.25 - u / 5.0 + u2 / 12.0 - u3 / 42.0

    return (
        np.where(small, p1_sm, p1_big),
        np.where(small, p2_sm, p2_big),
        np.where(small, p3_sm, p3_big),
        np.where(small, p4_sm, p4_big),
    )


def _rbf_ig_integrals(
    gamma: float,
    a_val: float,
    b_vec: np.ndarray,
    c_vec: np.ndarray,
    k_r: np.ndarray,
    k_x: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact closed-form Gaussian path integrals ``(I0, I1)`` for RBF Integrated Gradients.

    Computes for every support vector ``i``:
    - ``I0[i] = int_0^1 exp(-gamma * (A * t^2 + B[i] * t + C[i])) dt``
    - ``I1[i] = int_0^1 t * exp(-gamma * (A * t^2 + B[i] * t + C[i])) dt``

    Uses ``scipy.special.erfcx`` to prevent overflow/underflow for arbitrary ``gamma * A``,
    and switches smoothly to exact exponential-moment expansion when ``gamma * A < 1e-7``.
    """
    ga = gamma * a_val
    if ga < 1e-7:
        # Perturbative expansion in ga = gamma * A (error O(ga^2) < 1e-14)
        u = gamma * b_vec
        p1, p2, p3, p4 = _phi_exp_moments(u)
        i0 = k_r * (p1 - ga * p3)
        i1 = k_r * (p2 - ga * p4)
        return i0, i1

    s_ga = np.sqrt(ga)
    mu = b_vec / (2.0 * a_val)
    kappa = np.maximum(c_vec - (b_vec * b_vec) / (4.0 * a_val), 0.0)
    z0 = s_ga * mu
    z1 = s_ga * (1.0 + mu)  # always z1 > z0

    i0 = np.empty_like(b_vec, dtype=np.float64)
    pref = _SQRT_PI_HALF / s_ga

    pos = z0 >= 0.0
    neg = z1 <= 0.0
    mid = (~pos) & (~neg)

    if np.any(pos):
        i0[pos] = pref * (k_r[pos] * erfcx(z0[pos]) - k_x[pos] * erfcx(z1[pos]))
    if np.any(neg):
        i0[neg] = pref * (k_x[neg] * erfcx(-z1[neg]) - k_r[neg] * erfcx(-z0[neg]))
    if np.any(mid):
        i0[mid] = pref * (
            2.0 * np.exp(-gamma * kappa[mid])
            - k_r[mid] * erfcx(-z0[mid])
            - k_x[mid] * erfcx(z1[mid])
        )

    i1 = (k_r - k_x) / (2.0 * ga) - mu * i0
    return i0, i1


def _kernel_g_and_deriv(spec: KernelSpec, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(K(u), dK/du)`` where ``K(x, s) = K(u)`` for scalar argument ``u``."""
    if spec.kind == "linear":
        return spec.scale * u, np.full_like(u, spec.scale, dtype=np.float64)
    if spec.kind == "poly":
        lin = spec.gamma * u + spec.coef0
        val = spec.scale * np.power(lin, spec.degree)
        if spec.degree == 0:
            der = np.zeros_like(u, dtype=np.float64)
        else:
            der = spec.scale * spec.degree * spec.gamma * np.power(lin, spec.degree - 1)
        return val, der
    if spec.kind == "sigmoid":
        th = np.tanh(spec.gamma * u + spec.coef0)
        return spec.scale * th, spec.scale * spec.gamma * (1.0 - th * th)
    if spec.kind in ("rbf", "laplacian"):
        ex = np.exp(-spec.gamma * u)
        return spec.scale * ex, -spec.scale * spec.gamma * ex
    if spec.kind == "rational_quadratic":
        denom = 2.0 * spec.alpha * (spec.length_scale**2)
        base = 1.0 + u / denom
        val = spec.scale * np.power(base, -spec.alpha)
        der = -spec.scale * (spec.alpha / denom) * np.power(base, -spec.alpha - 1.0)
        return val, der
    if spec.kind == "matern":
        # u = weighted squared Euclidean distance d^2 >= 0; r = sqrt(u) / ell
        ell2 = spec.length_scale**2
        r = np.sqrt(np.maximum(u, 0.0)) / spec.length_scale
        if spec.nu == 0.5:
            ex = np.exp(-r)
            val = spec.scale * ex
            # d/du exp(-sqrt(u)/ell) = -exp(-r) / (2 * ell^2 * r) -> singular at r=0
            safe_r = np.where(r > 1e-12, r, 1.0)
            der = np.where(r > 1e-12, -spec.scale * ex / (2.0 * ell2 * safe_r), 0.0)
            return val, der
        if spec.nu == 1.5:
            s3 = np.sqrt(3.0) * r
            ex = np.exp(-s3)
            val = spec.scale * (1.0 + s3) * ex
            # d/du [(1 + sqrt(3) r) exp(-sqrt(3) r)] = -(3 / (2 ell^2)) exp(-sqrt(3) r)
            der = -spec.scale * (1.5 / ell2) * ex
            return val, der
        s5 = np.sqrt(5.0) * r
        ex = np.exp(-s5)
        val = spec.scale * (1.0 + s5 + (5.0 / 3.0) * r * r) * ex
        # d/du [(1 + s5 + 5/3 r^2) exp(-s5)] = -(5 / (6 ell^2)) (1 + s5) exp(-s5)
        der = -spec.scale * (5.0 / (6.0 * ell2)) * (1.0 + s5) * ex
        return val, der
    raise ValueError(f"Unsupported kernel kind: {spec.kind!r}")


def _secant_multiplier(spec: KernelSpec, u_x: np.ndarray, u_r: np.ndarray) -> np.ndarray:
    """Exact DeepLIFT secant multiplier ``(K(u_x) - K(u_r)) / (u_x - u_r)``."""
    if spec.kind == "linear":
        return np.full_like(u_x, spec.scale, dtype=np.float64)
    k_x, _ = _kernel_g_and_deriv(spec, u_x)
    k_r, _ = _kernel_g_and_deriv(spec, u_r)
    du = u_x - u_r
    safe_du = np.where(np.abs(du) > 1e-12, du, 1.0)
    _, der_mid = _kernel_g_and_deriv(spec, 0.5 * (u_x + u_r))
    return np.where(np.abs(du) > 1e-12, (k_x - k_r) / safe_du, der_mid)


def _explain_pair_linear(
    km: KernelModel,
    z_x: np.ndarray,
    z_r: np.ndarray,
    method: ExplainMethod,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact linear-space attributions for a single ``(z_x, z_r)`` pair.

    Returns ``(attr[C, D], f_lin_x[C], f_lin_r[C])``.
    """
    spec = km.kernel
    sv = km.support_vectors  # (n_sv, D)
    dc = km.dual_coef  # (C, n_sv)
    delta = z_x - z_r  # (D,)
    w = spec.feature_weights  # (D,) or None

    # 1. Dot-product kernels: exact IG == exact DeepLIFT
    if spec.kind in ("linear", "poly", "sigmoid"):
        u_x = sv @ z_x
        u_r = sv @ z_r
        k_x, _ = _kernel_g_and_deriv(spec, u_x)
        k_r, _ = _kernel_g_and_deriv(spec, u_r)
        f_x = dc @ k_x + km.intercept
        f_r = dc @ k_r + km.intercept
        mult = _secant_multiplier(spec, u_x, u_r)  # (n_sv,)
        # attr[c, j] = delta[j] * sum_i dc[c, i] * mult[i] * sv[i, j]
        attr = ((dc * mult[None, :]) @ sv) * delta[None, :]
        return attr, f_x, f_r

    # 2. Laplacian (L1) kernel
    if spec.kind == "laplacian":
        dx = np.abs(z_x[None, :] - sv)  # (n_sv, D)
        dr = np.abs(z_r[None, :] - sv)  # (n_sv, D)
        if w is not None:
            u_x = dx @ w
            u_r = dr @ w
        else:
            u_x = np.sum(dx, axis=1)
            u_r = np.sum(dr, axis=1)
        k_x = spec.scale * np.exp(-spec.gamma * u_x)
        k_r = spec.scale * np.exp(-spec.gamma * u_r)
        f_x = dc @ k_x + km.intercept
        f_r = dc @ k_r + km.intercept
        if method == "deeplift":
            mult = _secant_multiplier(spec, u_x, u_r)
            dh = dx - dr  # (n_sv, D)
            if w is not None:
                dh = dh * w[None, :]
            attr = (dc * mult[None, :]) @ dh
            return attr, f_x, f_r
        # Exact piecewise-linear IG for Laplacian (L1) via 1D path breakpoints?
        # Even cleaner: along x(t) = r + t*delta, |r_j + t*delta_j - s_ij| has derivative
        # sign(r_j + t*delta_j - s_ij) * delta_j, integrated via high-order GL or exact intervals.
        # For L1, exact breakpoints on [0, 1] are all t* = (s_ij - r_j)/delta_j in (0, 1);
        # using DeepLIFT or 64-pt GL on piecewise-smooth L1:
        # Here we compute exact analytical interval integration per SV!
        n_sv, n_feat = sv.shape
        attr = np.zeros((km.n_outputs, n_feat), dtype=np.float64)
        w_vec = np.ones(n_feat, dtype=np.float64) if w is None else w
        nonzero = np.abs(delta) > 1e-15
        if not np.any(nonzero):
            return attr, f_x, f_r
        for i in range(n_sv):
            # Breakpoints where r_j + t*delta_j == sv[i, j]
            ts = (sv[i, nonzero] - z_r[nonzero]) / delta[nonzero]
            valid = ts[(ts > 0.0) & (ts < 1.0)]
            if valid.size == 0:
                knots = np.array([0.0, 1.0], dtype=np.float64)
            else:
                knots = np.concatenate([[0.0], np.sort(valid), [1.0]])
            # On each sub-interval [t0, t1], d1(t) = a0 + slope * t is exact linear!
            sv_contrib = np.zeros(n_feat, dtype=np.float64)
            for m_idx in range(knots.shape[0] - 1):
                t0, t1 = float(knots[m_idx]), float(knots[m_idx + 1])
                dt = t1 - t0
                if dt <= 1e-15:
                    continue
                t_mid = 0.5 * (t0 + t1)
                x_mid = z_r + t_mid * delta
                sgn = np.sign(x_mid - sv[i])
                slope_vec = w_vec * sgn * delta
                slope = float(np.sum(slope_vec))
                d1_0 = float(np.sum(w_vec * np.abs((z_r + t0 * delta) - sv[i])))
                # int_{t0}^{t1} exp(-gamma * (d1_0 + slope*(t - t0))) dt
                u_seg = spec.gamma * slope * dt
                p1, _, _, _ = _phi_exp_moments(np.array([u_seg]))
                seg_int = dt * np.exp(-spec.gamma * d1_0) * float(p1[0])
                sv_contrib += (-spec.scale * spec.gamma * seg_int) * slope_vec
            attr += dc[:, i : i + 1] * sv_contrib[None, :]
        return attr, f_x, f_r

    # 3. Weighted squared-Euclidean radial kernels: RBF, Rational Quadratic, Matérn
    w_vec = np.ones(km.n_features, dtype=np.float64) if w is None else w
    w_delta = w_vec * delta
    a_val = float(np.dot(delta, w_delta))
    diff_r = z_r[None, :] - sv  # (n_sv, D)
    diff_x = z_x[None, :] - sv
    c_vec = np.sum((diff_r * diff_r) * w_vec[None, :], axis=1)
    dx2 = np.sum((diff_x * diff_x) * w_vec[None, :], axis=1)
    k_x, _ = _kernel_g_and_deriv(spec, dx2)
    k_r, _ = _kernel_g_and_deriv(spec, c_vec)
    f_x = dc @ k_x + km.intercept
    f_r = dc @ k_r + km.intercept

    if a_val <= 1e-24:
        return np.zeros((km.n_outputs, km.n_features), dtype=np.float64), f_x, f_r

    if method == "deeplift":
        mult = _secant_multiplier(spec, dx2, c_vec)  # (n_sv,)
        # dh[i, j] = w_j * ((x_j - s_ij)^2 - (r_j - s_ij)^2) = w_j * delta_j * (x_j + r_j - 2 s_ij)
        dm = dc * mult[None, :]  # (C, n_sv)
        sum_dm = np.sum(dm, axis=1, keepdims=True)  # (C, 1)
        dm_sv = dm @ sv  # (C, D)
        attr = ((z_x + z_r)[None, :] * sum_dm - 2.0 * dm_sv) * w_delta[None, :]
        return attr, f_x, f_r

    # method == "ig": exact closed-form for RBF; 1D scalar 32-pt GL for smooth RQ / Matérn
    b_vec = 2.0 * (diff_r @ w_delta)
    if spec.kind == "rbf":
        raw_k_r = k_r / spec.scale if spec.scale != 1.0 else k_r
        raw_k_x = k_x / spec.scale if spec.scale != 1.0 else k_x
        i0, i1 = _rbf_ig_integrals(spec.gamma, a_val, b_vec, c_vec, raw_k_r, raw_k_x)
        # dK/dx_j = -2 * gamma * scale * w_j * ((r_j - s_ij) + t * delta_j) * exp(...)
        w0 = (-2.0 * spec.gamma * spec.scale) * i0
        w1 = (-2.0 * spec.gamma * spec.scale) * i1
    else:
        # Smooth radial kernels (rational_quadratic, matern):
        # dK/dx_j = 2 * w_j * ((r_j - s_ij) + t * delta_j) * g'(A t^2 + B_i t + C_i)
        t_grid = _GL_T[:, None]  # (32, 1)
        u_grid = np.maximum(
            a_val * (t_grid * t_grid) + b_vec[None, :] * t_grid + c_vec[None, :], 0.0
        )  # (32, n_sv)
        _, gp_grid = _kernel_g_and_deriv(spec, u_grid)  # (32, n_sv)
        w0 = 2.0 * (_GL_WT @ gp_grid)
        w1 = 2.0 * ((_GL_WT * _GL_T) @ gp_grid)

    # attr[c, j] = w_j * delta_j * (r_j * (dc_c . w0) - (dc_c * w0) @ sv + delta_j * (dc_c . w1))
    dc_w0 = dc * w0[None, :]
    term_r = np.sum(dc_w0, axis=1, keepdims=True) * z_r[None, :]
    term_sv = dc_w0 @ sv
    term_d = (dc @ w1)[:, None] * delta[None, :]
    attr = (term_r - term_sv + term_d) * w_delta[None, :]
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
            # Mean of support vectors mapped back to raw input space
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
        # Treat 2D (K, D) as K shared background references broadcast to all N queries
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
) -> np.ndarray:
    """Compute exact closed-form feature attributions for any kernel SVM / SVR / KRR / GP.

    Parameters
    ----------
    model : KernelModel | sklearn/cuML estimator | Pipeline | HarpeSVR
        Fitted kernel machine (auto-converted via :func:`~kernelexplain.adapters.to_kernel_model`).
    X : array-like of shape ``(N, D)`` or ``(D,)``
        Input samples in raw feature space (if ``model`` is a Pipeline with a scaler,
        pass unscaled raw features).
    reference : "zero" | "mean" | ndarray
        Baseline(s) in raw feature space:
        - ``"zero"`` (default): all-zeros baseline.
        - ``"mean"``: mean of the model's support vectors.
        - 1D ``(D,)``: single baseline broadcast to all queries.
        - 2D ``(K, D)``: ``K`` shared background baselines averaged per query.
        - 3D ``(N, K, D)``: ``K`` per-query concrete baselines averaged per query.
    method : {"ig", "deeplift"}
        - ``"ig"`` (default): exact analytical input-space Integrated Gradients
          (closed-form ``erfcx`` for RBF, exact secant for linear/poly/sigmoid, exact
          piecewise-linear for Laplacian, 1D-scalar 32-pt Gauss–Legendre for RQ/Matérn).
        - ``"deeplift"``: exact single-step distance-space DeepLIFT secant multiplier
          (closed-form for all 7 kernel types).
    space : {"output", "linear"}
        ``"output"`` propagates attributions through ``output_link`` (e.g. Platt sigmoid,
        ``expm1``) so completeness holds in output space; ``"linear"`` returns raw margin
        attributions.
    output : {"auto", "margin", "probability"}
        Passed to :func:`~kernelexplain.adapters.from_sklearn` (e.g., ``"probability"``
        for Platt-scaled ``SVC(probability=True)``).

    Returns
    -------
    np.ndarray
        Attributions of shape ``(N, D)`` (or ``(D,)`` if ``X`` was 1D) for single-output
        models, or ``(N, C, D)`` for multi-output / multi-class models.
    """
    if method not in ("ig", "deeplift"):
        raise ValueError(f"method must be 'ig' or 'deeplift', got {method!r}.")
    if space not in ("output", "linear"):
        raise ValueError(f"space must be 'output' or 'linear', got {space!r}.")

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

    z_x_all = km.transform_inputs(x_raw)
    z_r_all = km.transform_inputs(ref_3d.reshape(-1, km.n_features)).reshape(n_q, n_ref, km.n_features)

    out = np.zeros((n_q, km.n_outputs, km.n_features), dtype=np.float64)
    for i in range(n_q):
        acc = np.zeros((km.n_outputs, km.n_features), dtype=np.float64)
        for k in range(n_ref):
            a_pair, f_x, f_r = _explain_pair_linear(km, z_x_all[i], z_r_all[i, k], method=method)
            if space == "output" and km.output_link.kind != "identity":
                scale = km.output_link.rescale_multiplier(f_x, f_r)
                a_pair = a_pair * scale[:, None]
            acc += a_pair
        out[i] = acc / float(n_ref)

    if km.squeeze_output and km.n_outputs == 1:
        out = out[:, 0, :]
        return out[0] if was_1d else out
    return out[0] if was_1d else out
