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


def _numerical_output_ig(
    km: KernelModel, x: np.ndarray, r: np.ndarray, n_steps: int = 200, eps: float = 1e-6
) -> np.ndarray:
    """High-order Gauss-Legendre numerical IG directly on ``km.predict`` (output space)."""
    nodes, weights = np.polynomial.legendre.leggauss(n_steps)
    t_grid = 0.5 * (nodes + 1.0)
    w_grid = 0.5 * weights
    delta = x - r
    n_feat = x.shape[0]
    grad_avg = np.zeros((km.n_outputs, n_feat), dtype=np.float64)

    for t, wt in zip(t_grid, w_grid):
        xt = r + t * delta
        for j in range(n_feat):
            xp = xt.copy()
            xm = xt.copy()
            xp[j] += eps
            xm[j] -= eps
            yp = np.asarray(km.predict(xp)).reshape(-1)
            ym = np.asarray(km.predict(xm)).reshape(-1)
            grad_avg[:, j] += wt * (yp - ym) / (2.0 * eps)
    return grad_avg * delta[None, :]


@pytest.mark.parametrize(
    "spec",
    [
        KernelSpec(kind="matern", length_scale=0.05, nu=0.5, scale=1.3),
        KernelSpec(kind="matern", length_scale=1.0, nu=0.5, scale=1.1),
        KernelSpec(kind="matern", length_scale=0.05, nu=1.5, scale=1.2),
        KernelSpec(kind="matern", length_scale=0.05, nu=2.5, scale=0.9),
        KernelSpec(kind="rational_quadratic", length_scale=0.05, alpha=1.0, scale=1.4),
        KernelSpec(kind="rational_quadratic", length_scale=0.05, alpha=50.0, scale=1.0),
    ],
)
def test_matern_and_rq_stiff_and_through_sv_exactness(spec: KernelSpec) -> None:
    # Include: (0) chord passing directly through SV0 (t*=0.3, kappa=0),
    # (1) chord with tiny perpendicular offset 1e-4 from SV1,
    # (2) baseline equal to SV2 (r == SV2, kappa=0, t*=0),
    # (3) generic off-chord SV3
    sv = np.array(
        [
            [0.3, 0.3, 0.3],
            [0.4 + 1e-4, 0.4 - 1e-4, 0.4],
            [0.0, 0.0, 0.0],
            [0.7, -0.2, 0.5],
        ],
        dtype=np.float64,
    )
    dc = np.array([[1.1, -0.8, 0.6, -1.2], [-0.5, 0.9, -0.4, 0.7]], dtype=np.float64)
    km = KernelModel(
        support_vectors=sv,
        dual_coef=dc,
        intercept=np.array([0.2, -0.1]),
        kernel=spec,
        squeeze_output=False,
    )
    r = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    x = np.array([1.0, 1.0, 1.0], dtype=np.float64)
    diff_f = km.predict(x)[0] - km.predict(r)[0]

    got_cpu = ke.explain(km, x, reference=r, method="ig", backend="cpu")
    np.testing.assert_allclose(got_cpu.sum(axis=1), diff_f, rtol=1e-11, atol=1e-11)

    # Check exact agreement against high-order numerical IG on smooth off-SV geometry
    x_smooth = np.array([0.85, 0.15, 0.65], dtype=np.float64)
    r_smooth = np.array([-0.15, 0.45, -0.25], dtype=np.float64)
    got_smooth = ke.explain(km, x_smooth, reference=r_smooth, method="ig", backend="cpu")
    expected_smooth = _numerical_ig(km, x_smooth, r_smooth, n_steps=400, eps=1e-7)
    np.testing.assert_allclose(got_smooth, expected_smooth, rtol=1e-5, atol=1e-6)

    # Check batch-parallel (B >= 16), SV-parallel (B < 16), and CuPy GPU parity
    rng = np.random.default_rng(19)
    xb = np.vstack([x[None, :], rng.uniform(-0.5, 1.2, size=(19, 3))])
    rb = np.vstack([r[None, :], rng.uniform(-0.5, 1.2, size=(19, 3))])
    p_big = ke.explain(km, xb, reference=rb[:, None, :], method="ig", backend="cpu", batch_size=20)
    p_sm = ke.explain(km, xb, reference=rb[:, None, :], method="ig", backend="cpu", batch_size=4)
    np.testing.assert_allclose(p_sm, p_big, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(p_big.sum(axis=2), km.predict(xb) - km.predict(rb), rtol=1e-10, atol=1e-10)
    if ke.cupy_available():
        p_cp = ke.explain(km, xb, reference=rb[:, None, :], method="ig", backend="cupy", batch_size=20)
        np.testing.assert_allclose(p_cp, p_big, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize(
    "kernel",
    [
        KernelSpec(kind="rbf", gamma=0.5),
        KernelSpec(kind="poly", gamma=0.3, coef0=0.8, degree=3),
        KernelSpec(kind="matern", length_scale=1.2, nu=1.5),
        KernelSpec(kind="rational_quadratic", length_scale=1.1, alpha=2.0),
        KernelSpec(kind="laplacian", gamma=0.35),
    ],
)
@pytest.mark.parametrize(
    "link",
    [
        ke.OutputLink(kind="sigmoid", platt_a=2.5, platt_b=0.2),
        ke.OutputLink(kind="expm1", y_scale=0.6, y_center=0.1),
        ke.OutputLink(
            kind="ovr_sigmoid",
            platt_a=np.array([2.2, 1.4, 3.1]),
            platt_b=np.array([0.1, -0.4, 0.3]),
        ),
    ],
)
def test_nonlinear_output_link_true_ig_matches_numerical(
    kernel: KernelSpec, link: ke.OutputLink
) -> None:
    rng = np.random.default_rng(5)
    n_sv, n_feat = 16, 5
    n_out = 3 if link.kind == "ovr_sigmoid" else 1
    km = KernelModel(
        support_vectors=rng.normal(size=(n_sv, n_feat)),
        dual_coef=rng.normal(scale=1.5, size=(n_out, n_sv)),
        intercept=np.linspace(-0.2, 0.2, n_out),
        kernel=kernel,
        output_link=link,
        squeeze_output=False,
    )
    r = rng.normal(0.0, 0.5, size=n_feat)
    x = rng.normal(0.3, 0.7, size=n_feat)

    got_cpu = ke.explain(km, x, reference=r, method="ig", space="output", backend="cpu")
    expected = _numerical_output_ig(
        km, x, r, n_steps=400 if kernel.kind == "laplacian" else 200, eps=1e-6
    )
    diff_y = km.predict(x)[0] - km.predict(r)[0]

    # Exact completeness in output space
    np.testing.assert_allclose(got_cpu.sum(axis=1), diff_y, rtol=1e-10, atol=1e-10)
    if kernel.kind == "laplacian":
        np.testing.assert_allclose(got_cpu, expected, rtol=2e-3, atol=2e-3)
    else:
        np.testing.assert_allclose(got_cpu, expected, rtol=1e-6, atol=1e-7)

    # For ovr_sigmoid, sum across classes of each feature attribution must be 0
    if link.kind == "ovr_sigmoid":
        np.testing.assert_allclose(got_cpu.sum(axis=0), 0.0, atol=1e-10)

    # Verify opt-in space="output_rescale" behavior
    if link.is_coupled:
        with pytest.raises(ValueError, match="ovr_sigmoid"):
            ke.explain(km, x, reference=r, method="ig", space="output_rescale")
    else:
        phi_lin = ke.explain(km, x, reference=r, method="ig", space="linear", backend="cpu")
        phi_res = ke.explain(km, x, reference=r, method="ig", space="output_rescale", backend="cpu")
        mult = link.rescale_multiplier(km.predict_linear(x), km.predict_linear(r))[0]
        np.testing.assert_allclose(phi_res, phi_lin * mult[:, None], rtol=1e-12, atol=1e-12)

    if ke.cupy_available():
        got_gpu = ke.explain(km, x, reference=r, method="ig", space="output", backend="cupy")
        np.testing.assert_allclose(got_gpu, got_cpu, rtol=1e-10, atol=1e-10)
        got_gpu_f32 = ke.explain(
            km, x, reference=r, method="ig", space="output", backend="cupy", dtype="float32"
        )
        np.testing.assert_allclose(got_gpu_f32, got_cpu, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize(
    "kernel",
    [
        KernelSpec(kind="linear", scale=1.3),
        KernelSpec(kind="poly", gamma=0.3, coef0=1.0, degree=3, scale=0.8),
        KernelSpec(kind="sigmoid", gamma=0.2, coef0=-0.2, scale=1.2),
        KernelSpec(kind="rbf", gamma=0.5, scale=1.4),
        KernelSpec(kind="rbf", gamma=0.3, scale=1.1, feature_weights=np.array([0.5, 1.5, 0.8, 2.0, 1.1, 0.9])),
        KernelSpec(kind="laplacian", gamma=0.35, scale=1.2),
        KernelSpec(kind="rational_quadratic", length_scale=1.2, alpha=2.5, scale=1.3),
        KernelSpec(kind="matern", length_scale=1.4, nu=0.5, scale=1.1),
        KernelSpec(kind="matern", length_scale=1.4, nu=1.5, scale=1.1),
        KernelSpec(kind="matern", length_scale=1.4, nu=2.5, scale=0.9),
    ],
)
def test_mixed_precision_fp32_all_kernels_and_auto_sv_dtype(kernel: KernelSpec) -> None:
    rng = np.random.default_rng(101)
    n_sv, n_feat = 48, 6
    sv32 = rng.normal(0.0, 0.8, size=(n_sv, n_feat)).astype(np.float32)
    dc = rng.normal(0.0, 0.6, size=(2, n_sv))
    b = np.array([0.15, -0.25])

    km32 = KernelModel(sv32, dc, b, kernel=kernel, squeeze_output=False)
    assert km32.support_vectors.dtype == np.float32
    assert km32.sv_dtype == np.float32
    assert km32.dual_coef.dtype == np.float64

    km64 = KernelModel(sv32.astype(np.float64), dc, b, kernel=kernel, squeeze_output=False)
    r = rng.normal(0.0, 0.5, size=(12, n_feat))
    x = r.copy()
    # Mix tiny perturbation (exercises RBF f32 ga < 1e-3 double fallback) and normal perturbation
    x[:3] += 1e-4 * rng.normal(size=(3, n_feat))
    x[3:] += 1.2 * rng.normal(size=(9, n_feat))

    np.testing.assert_allclose(km32.predict(x), km64.predict(x), rtol=1e-5, atol=1e-5)

    for m in ("ig", "deeplift"):
        ref_cpu = ke.explain(km64, x, reference=r[:, None, :], method=m, backend="cpu", dtype="float64")
        # CPU always computes in float64 even for float32 KernelModel
        got_cpu_auto = ke.explain(km32, x, reference=r[:, None, :], method=m, backend="cpu", dtype="auto")
        np.testing.assert_allclose(got_cpu_auto, ref_cpu, rtol=1e-11, atol=1e-11)

        if ke.cupy_available():
            got_gpu_auto = ke.explain(
                km32, x, reference=r[:, None, :], method=m, backend="cupy", dtype="auto"
            )
            got_gpu_f32 = ke.explain(
                km64, x, reference=r[:, None, :], method=m, backend="cupy", dtype="float32"
            )
            np.testing.assert_allclose(got_gpu_auto, ref_cpu, rtol=1e-4, atol=1e-5)
            np.testing.assert_allclose(got_gpu_f32, ref_cpu, rtol=1e-4, atol=1e-5)
            np.testing.assert_allclose(
                got_gpu_auto.sum(axis=2), km32.predict(x) - km32.predict(r), rtol=1e-4, atol=1e-5
            )


@pytest.mark.parametrize(
    "kernel",
    [
        KernelSpec(kind="rbf", gamma=0.4, scale=1.3),
        KernelSpec(kind="poly", gamma=0.25, coef0=0.9, degree=3, scale=0.8),
        KernelSpec(kind="laplacian", gamma=0.35, scale=1.1),
        KernelSpec(kind="matern", length_scale=1.3, nu=1.5, scale=1.2),
        KernelSpec(kind="rational_quadratic", length_scale=1.1, alpha=2.0, scale=1.1),
    ],
)
def test_sv_chunk_and_kernel_explainer_parity(kernel: KernelSpec) -> None:
    rng = np.random.default_rng(202)
    n_sv, n_feat = 55, 6
    sv = rng.normal(0.0, 0.8, size=(n_sv, n_feat))
    dc = rng.normal(0.0, 0.5, size=(2, n_sv))
    b = np.array([0.2, -0.3])

    km_lin = KernelModel(
        sv,
        dc,
        b,
        kernel=kernel,
        output_link=ke.OutputLink(kind="affine", y_scale=np.array([1.5, -0.8]), y_center=np.array([0.1, 0.2])),
        squeeze_output=False,
    )
    km_nl = KernelModel(
        sv,
        dc[:1],
        b[:1],
        kernel=kernel,
        output_link=ke.OutputLink(kind="sigmoid", platt_a=2.0, platt_b=-0.1),
        squeeze_output=True,
    )
    x = rng.normal(0.2, 0.7, size=(10, n_feat))
    r = rng.normal(0.0, 0.5, size=(2, n_feat))

    methods: list[str] = ["ig", "deeplift"]
    if kernel.kind in ("rbf", "poly", "laplacian"):
        methods.append("shapley")

    # CPU exact parity: unchunked vs sv_chunk=13 (tests ragged tail chunk 55 = 4*13 + 3)
    with ke.KernelExplainer(km_lin, backend="cpu", sv_chunk=13) as exp_cpu:
        assert exp_cpu.sv_chunk == 13
        for m in methods:
            ref = ke.explain(km_lin, x, reference=r, method=m, backend="cpu")
            got = exp_cpu.explain(x, reference=r, method=m, batch_size=4)
            np.testing.assert_allclose(got, ref, rtol=1e-11, atol=1e-11)
    with pytest.raises(RuntimeError, match="closed"):
        exp_cpu.explain(x, reference=r)

    # Nonlinear link 2-pass SV-chunk parity on CPU
    ref_nl = ke.explain(km_nl, x[:4], reference=r[0], method="ig", backend="cpu")
    got_nl = ke.explain(km_nl, x[:4], reference=r[0], method="ig", backend="cpu", sv_chunk=13)
    np.testing.assert_allclose(got_nl, ref_nl, rtol=1e-10, atol=1e-10)

    if ke.cupy_available():
        import cupy as cp

        prev_ct = cp._core.get_compute_type(np.float32)
        with ke.KernelExplainer(
            km_lin, backend="cupy", dtype="float32", sv_chunk=13, tf32=False
        ) as exp_gpu:
            assert exp_gpu.backend == "cupy"
            assert exp_gpu.dtype == np.dtype(np.float32)
            assert exp_gpu.sv_chunk == 13
            assert exp_gpu.tf32 is False
            for m in methods:
                ref = ke.explain(km_lin, x, reference=r, method=m, backend="cpu")
                got = exp_gpu.explain(x, reference=r, method=m, batch_size=4)
                np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-5)
        assert cp._core.get_compute_type(np.float32) == prev_ct

        got_nl_gpu = ke.explain(
            km_nl, x[:4], reference=r[0], method="ig", backend="cupy", dtype="float32", sv_chunk=13
        )
        np.testing.assert_allclose(got_nl_gpu, ref_nl, rtol=1e-4, atol=1e-5)
