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

    # Verify exact Numba CPU parity (both small B < 16 and large B >= 16)
    if ke.numba_available():
        x_batch = rng.normal(0.2, 0.9, size=(20, n_feat))
        r_batch = rng.normal(0.0, 0.5, size=(2, n_feat))
        for m in ("ig", "deeplift"):
            p_np_1 = ke.explain(km, x, reference=r, method=m, backend="numpy")
            p_nb_1 = ke.explain(km, x, reference=r, method=m, backend="numba")
            np.testing.assert_allclose(p_nb_1, p_np_1, rtol=1e-11, atol=1e-11)

            p_np_b = ke.explain(km, x_batch, reference=r_batch, method=m, backend="numpy", batch_size=24)
            p_nb_b = ke.explain(km, x_batch, reference=r_batch, method=m, backend="numba", batch_size=24)
            np.testing.assert_allclose(p_nb_b, p_np_b, rtol=1e-11, atol=1e-11)

    # Verify exact CuPy GPU parity when CuPy is available
    if ke.cupy_available():
        x_batch = rng.normal(0.2, 0.9, size=(12, n_feat))
        r_batch = rng.normal(0.0, 0.5, size=(3, n_feat))
        for m in ("ig", "deeplift"):
            p_np = ke.explain(km, x_batch, reference=r_batch, method=m, backend="numpy", batch_size=5)
            p_cp = ke.explain(km, x_batch, reference=r_batch, method=m, backend="cupy", batch_size=5)
            np.testing.assert_allclose(p_cp, p_np, rtol=1e-11, atol=1e-11)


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
    for m in ("ig", "deeplift"):
        p_np = ke.explain(km, x, reference=r[:, None, :], method=m, backend="numpy", batch_size=20)
        if ke.numba_available():
            # Test both B=20 (batch-parallel) and B=4 (SV-parallel)
            p_nb_big = ke.explain(km, x, reference=r[:, None, :], method=m, backend="numba", batch_size=20)
            p_nb_sm = ke.explain(km, x, reference=r[:, None, :], method=m, backend="numba", batch_size=4)
            np.testing.assert_allclose(p_nb_big, p_np, rtol=1e-11, atol=1e-11)
            np.testing.assert_allclose(p_nb_sm, p_np, rtol=1e-11, atol=1e-11)
        if ke.cupy_available():
            p_cp = ke.explain(km, x, reference=r[:, None, :], method=m, backend="cupy", batch_size=4)
            np.testing.assert_allclose(p_cp, p_np, rtol=1e-11, atol=1e-11)


def test_laplacian_ig_and_deeplift_ties_endpoints_and_ard_numba_parity() -> None:
    if not ke.numba_available():
        pytest.skip("Numba unavailable")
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
    for m in ("ig", "deeplift"):
        p_np = ke.explain(km, x, reference=r[:, None, :], method=m, backend="numpy", batch_size=18)
        p_nb_big = ke.explain(km, x, reference=r[:, None, :], method=m, backend="numba", batch_size=18)
        p_nb_sm = ke.explain(km, x, reference=r[:, None, :], method=m, backend="numba", batch_size=4)
        np.testing.assert_allclose(p_nb_big, p_np, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(p_nb_sm, p_np, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(p_nb_big.sum(axis=2), diff_f, rtol=1e-11, atol=1e-11)
        if ke.cupy_available():
            p_cp = ke.explain(km, x, reference=r[:, None, :], method=m, backend="cupy", batch_size=18)
            np.testing.assert_allclose(p_cp, p_np, rtol=1e-11, atol=1e-11)
