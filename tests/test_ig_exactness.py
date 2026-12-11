"""Verify closed-form Integrated Gradients against high-order Gauss-Legendre numerical IG."""

from __future__ import annotations

import numpy as np
import pytest

import kernelexplain as ke
from kernelexplain import KernelModel, KernelSpec


def _numerical_ig(
    km: KernelModel, x: np.ndarray, r: np.ndarray, n_steps: int = 200, eps: float = 1e-6
) -> np.ndarray:
    """High-order Gauss-Legendre numerical Integrated Gradients in raw input space."""
    nodes, weights = np.polynomial.legendre.leggauss(n_steps)
    t_grid = 0.5 * (nodes + 1.0)
    w_grid = 0.5 * weights
    delta = x - r
    n_feat = x.shape[0]
    grad_avg = np.zeros((km.n_outputs, n_feat), dtype=np.float64)

    for t, wt in zip(t_grid, w_grid):
        xt = r + t * delta
        # Central finite difference gradient of linear margin at xt
        for j in range(n_feat):
            xp = xt.copy()
            xm = xt.copy()
            xp[j] += eps
            xm[j] -= eps
            df = (km.predict_linear(xp)[0] - km.predict_linear(xm)[0]) / (2.0 * eps)
            grad_avg[:, j] += wt * df
    return grad_avg * delta[None, :]


@pytest.mark.parametrize("gamma", [1e-6, 1e-3, 0.1, 1.0, 15.0, 80.0])
@pytest.mark.parametrize("scale_delta", [1e-4, 0.5, 5.0])
@pytest.mark.parametrize("use_ard", [False, True])
def test_rbf_closed_form_ig_matches_numerical_quadrature(
    gamma: float, scale_delta: float, use_ard: bool
) -> None:
    rng = np.random.default_rng(100 + int(use_ard))
    n_sv, n_feat = 40, 6
    sv = rng.normal(0.0, 1.0, size=(n_sv, n_feat))
    dc = rng.normal(0.0, 0.8, size=(2, n_sv))
    b = np.array([0.25, -0.4])
    fw = rng.uniform(0.2, 3.0, size=n_feat) if use_ard else None
    km = KernelModel(
        support_vectors=sv,
        dual_coef=dc,
        intercept=b,
        kernel=KernelSpec(kind="rbf", gamma=gamma, scale=1.7, feature_weights=fw),
        squeeze_output=False,
    )

    r = rng.normal(0.0, 0.8, size=n_feat)
    x = r + scale_delta * rng.normal(0.0, 1.0, size=n_feat)

    got = ke.explain(km, x, reference=r, method="ig")
    expected_num = _numerical_ig(km, x, r, n_steps=160)

    # 1. Exact completeness: sum(phi) == f(x) - f(r)
    diff_f = km.predict(x)[0] - km.predict(r)[0]
    np.testing.assert_allclose(got.sum(axis=1), diff_f, rtol=1e-11, atol=1e-11)

    # 2. Matches numerical Gauss-Legendre IG across all gamma & perturbation regimes
    np.testing.assert_allclose(got, expected_num, rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize(
    "kernel",
    [
        KernelSpec(kind="linear", scale=1.3),
        KernelSpec(kind="poly", gamma=0.4, coef0=1.2, degree=3, scale=0.8),
        KernelSpec(kind="sigmoid", gamma=0.25, coef0=-0.3, scale=1.5),
        KernelSpec(kind="rational_quadratic", length_scale=1.2, alpha=2.5, scale=1.4),
        KernelSpec(kind="matern", length_scale=1.5, nu=0.5, scale=1.05),
        KernelSpec(kind="matern", length_scale=1.5, nu=1.5, scale=1.1),
        KernelSpec(kind="matern", length_scale=1.5, nu=2.5, scale=0.9),
        KernelSpec(kind="laplacian", gamma=0.35, scale=1.2),
    ],
)
def test_all_kernels_ig_and_deeplift_completeness_and_quadrature(kernel: KernelSpec) -> None:
    rng = np.random.default_rng(42)
    n_sv, n_feat = 30, 5
    km = KernelModel(
        support_vectors=rng.normal(0.0, 1.0, size=(n_sv, n_feat)),
        dual_coef=rng.normal(0.0, 0.7, size=(1, n_sv)),
        intercept=np.array([0.15]),
        kernel=kernel,
        squeeze_output=True,
    )
    r = rng.normal(0.0, 0.5, size=n_feat)
    x = rng.normal(0.3, 0.9, size=n_feat)

    diff_f = float(km.predict(x)[0] - km.predict(r)[0])

    phi_ig = ke.explain(km, x, reference=r, method="ig")
    phi_dl = ke.explain(km, x, reference=r, method="deeplift")

    # Exact completeness for BOTH methods
    assert float(np.sum(phi_ig)) == pytest.approx(diff_f, rel=1e-10, abs=1e-10)
    assert float(np.sum(phi_dl)) == pytest.approx(diff_f, rel=1e-10, abs=1e-10)

    # For dot-product kernels, IG and DeepLIFT must be bit-identical
    if kernel.kind in ("linear", "poly", "sigmoid"):
        np.testing.assert_allclose(phi_ig, phi_dl, rtol=1e-12, atol=1e-12)

    # Verify IG against high-order numerical quadrature (for smooth kernels)
    if kernel.kind != "laplacian" and not (kernel.kind == "matern" and kernel.nu == 0.5):
        expected = _numerical_ig(km, x, r, n_steps=160)[0]
        np.testing.assert_allclose(phi_ig, expected, rtol=1e-6, atol=1e-7)
    else:
        # Laplacian and Matérn nu=0.5 have piecewise-smooth kinks, verify against dense quadrature
        expected = _numerical_ig(km, x, r, n_steps=400, eps=1e-7)[0]
        np.testing.assert_allclose(phi_ig, expected, rtol=1e-3, atol=1e-3)

    # Verify small-batch (SV-parallel) vs large-batch (batch-parallel) CPU parity & CuPy GPU parity
    x_batch = rng.normal(0.2, 0.9, size=(20, n_feat))
    r_batch = rng.normal(0.0, 0.5, size=(2, n_feat))
    for m in ("ig", "deeplift"):
        p_cpu_sm = ke.explain(km, x_batch, reference=r_batch, method=m, backend="cpu", batch_size=5)
        p_cpu_big = ke.explain(
            km, x_batch, reference=r_batch, method=m, backend="cpu", batch_size=24
        )
        np.testing.assert_allclose(p_cpu_sm, p_cpu_big, rtol=1e-11, atol=1e-11)
        if ke.cupy_available():
            p_cp = ke.explain(
                km, x_batch, reference=r_batch, method=m, backend="cupy", batch_size=5
            )
            np.testing.assert_allclose(p_cp, p_cpu_big, rtol=1e-11, atol=1e-11)


def test_rbf_ig_and_deeplift_mixed_regime_backend_parity() -> None:
    rng = np.random.default_rng(77)
    n_sv, n_feat = 160, 8
    km = KernelModel(
        support_vectors=rng.normal(0.0, 1.0, size=(n_sv, n_feat)),
        dual_coef=rng.normal(0.0, 0.7, size=(2, n_sv)),
        intercept=np.array([0.1, -0.2]),
        kernel=KernelSpec(kind="rbf", gamma=1.5, scale=1.3, feature_weights=rng.uniform(0.3, 2.0, n_feat)),
        squeeze_output=False,
    )
    r = rng.normal(0.0, 0.5, size=(20, n_feat))
    x = r.copy()
    # Mix exact-zero, tiny perturbation (ga < 1e-7), and large perturbation (ga >> 1) in one batch
    x[1:5] += 1e-5 * rng.normal(size=(4, n_feat))
    x[5:] += 2.0 * rng.normal(size=(15, n_feat))
    diff_f = km.predict(x) - km.predict(r)
    for m in ("ig", "deeplift"):
        # Test both B=20 (batch-parallel) and B=4 (SV-parallel) on CPU
        p_cpu_big = ke.explain(km, x, reference=r[:, None, :], method=m, backend="cpu", batch_size=20)
        p_cpu_sm = ke.explain(km, x, reference=r[:, None, :], method=m, backend="cpu", batch_size=4)
        np.testing.assert_allclose(p_cpu_sm, p_cpu_big, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(p_cpu_big.sum(axis=2), diff_f, rtol=1e-11, atol=1e-11)
        if ke.cupy_available():
            p_cp = ke.explain(km, x, reference=r[:, None, :], method=m, backend="cupy", batch_size=4)
            np.testing.assert_allclose(p_cp, p_cpu_big, rtol=1e-11, atol=1e-11)


def _naive_laplacian_ig(km: KernelModel, x: np.ndarray, r: np.ndarray) -> np.ndarray:
    """Reference O(D^2) piecewise-linear Laplacian IG for verifying the O(D log D) knot sweep."""
    spec = km.kernel
    sv = km.support_vectors
    dc = km.dual_coef
    n_b, n_feat = x.shape
    w_vec = np.ones(n_feat) if spec.feature_weights is None else spec.feature_weights
    out = np.zeros((n_b, km.n_outputs, n_feat), dtype=np.float64)
    for b in range(n_b):
        delta = x[b] - r[b]
        nz = np.abs(delta) > 1e-15
        if not np.any(nz):
            continue
        for i in range(sv.shape[0]):
            ts = (sv[i, nz] - r[b, nz]) / delta[nz]
            valid = ts[(ts > 0.0) & (ts < 1.0)]
            knots = np.concatenate([[0.0], np.sort(valid), [1.0]])
            sv_c = np.zeros(n_feat, dtype=np.float64)
            for k in range(knots.shape[0] - 1):
                t0, t1 = float(knots[k]), float(knots[k + 1])
                dt = t1 - t0
                if dt <= 1e-15:
                    continue
                sgn = np.sign((r[b] + 0.5 * (t0 + t1) * delta) - sv[i])
                svec = w_vec * sgn * delta
                slope = float(np.sum(svec))
                d0 = float(np.sum(w_vec * np.abs((r[b] + t0 * delta) - sv[i])))
                u = spec.gamma * slope * dt
                p1 = 1.0 - 0.5 * u + u * u / 6.0 if abs(u) < 1e-3 else -np.expm1(-u) / u
                sv_c += (-spec.scale * spec.gamma * dt * np.exp(-spec.gamma * d0) * p1) * svec
            out[b] += dc[:, i : i + 1] * sv_c[None, :]
    return out


def test_laplacian_ig_and_deeplift_ties_endpoints_and_ard() -> None:
    rng = np.random.default_rng(123)
    n_sv, n_feat = 140, 7
    sv = rng.normal(0.0, 1.0, size=(n_sv, n_feat))
    # Force exact knot ties (t=0.5 on features 0,1), endpoint hits (r==sv on feat 2, x==sv on feat 3)
    r = np.zeros((18, n_feat), dtype=np.float64)
    x = np.ones((18, n_feat), dtype=np.float64)
    x[:, 4] = r[:, 4]  # zero delta feature
    x[0] = r[0]  # completely identical query/ref row
    sv[0, 0] = 0.5
    sv[0, 1] = 0.5
    sv[0, 2] = 0.0
    sv[0, 3] = 1.0
    sv[1, :4] = 0.25

    km = KernelModel(
        support_vectors=sv,
        dual_coef=rng.normal(0.0, 0.5, size=(2, n_sv)),
        intercept=np.array([0.3, -0.1]),
        kernel=KernelSpec(kind="laplacian", gamma=0.4, scale=1.2, feature_weights=rng.uniform(0.5, 2.0, n_feat)),
        squeeze_output=False,
    )
    diff_f = km.predict(x) - km.predict(r)
    ref_ig = _naive_laplacian_ig(km, x, r)
    for m in ("ig", "deeplift"):
        p_cpu_big = ke.explain(km, x, reference=r[:, None, :], method=m, backend="cpu", batch_size=18)
        p_cpu_sm = ke.explain(km, x, reference=r[:, None, :], method=m, backend="cpu", batch_size=4)
        np.testing.assert_allclose(p_cpu_sm, p_cpu_big, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(p_cpu_big.sum(axis=2), diff_f, rtol=1e-11, atol=1e-11)
        if m == "ig":
            np.testing.assert_allclose(p_cpu_big, ref_ig, rtol=1e-11, atol=1e-11)
        if ke.cupy_available():
            p_cp = ke.explain(km, x, reference=r[:, None, :], method=m, backend="cupy", batch_size=18)
            np.testing.assert_allclose(p_cp, p_cpu_big, rtol=1e-11, atol=1e-11)
