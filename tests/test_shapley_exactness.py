"""Verify exact polynomial-time interventional Shapley against brute-force 2^D enumeration."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

import kernelexplain as ke
from kernelexplain import KernelModel, KernelSpec


def _brute_force_shapley(km: KernelModel, x: np.ndarray, r: np.ndarray) -> np.ndarray:
    """Exact O(2^D) interventional Shapley values in raw input space."""
    n_feat = x.shape[0]
    phi = np.zeros((km.n_outputs, n_feat), dtype=np.float64)
    for j in range(n_feat):
        others = [k for k in range(n_feat) if k != j]
        for size in range(n_feat):
            w = math.factorial(size) * math.factorial(n_feat - 1 - size) / math.factorial(n_feat)
            for subset in itertools.combinations(others, size):
                z0 = r.copy()
                for idx in subset:
                    z0[idx] = x[idx]
                z1 = z0.copy()
                z1[j] = x[j]
                phi[:, j] += w * (km.predict_linear(z1)[0] - km.predict_linear(z0)[0])
    return phi


@pytest.mark.parametrize(
    "kernel",
    [
        KernelSpec(kind="linear", scale=1.3),
        KernelSpec(kind="poly", gamma=0.4, coef0=1.2, degree=1, scale=0.8),
        KernelSpec(kind="poly", gamma=0.4, coef0=1.2, degree=2, scale=0.8),
        KernelSpec(kind="poly", gamma=0.4, coef0=1.2, degree=3, scale=0.8),
        KernelSpec(kind="poly", gamma=0.35, coef0=0.9, degree=4, scale=0.7),
        KernelSpec(kind="poly", gamma=0.3, coef0=0.8, degree=5, scale=0.6),
        KernelSpec(kind="rbf", gamma=0.25, scale=1.5),
        KernelSpec(kind="rbf", gamma=40.0, scale=1.2),
        KernelSpec(
            kind="rbf",
            gamma=0.3,
            scale=1.4,
            feature_weights=np.array([0.4, 1.2, 2.5, 0.7, 1.8, 0.9, 1.5]),
        ),
        KernelSpec(kind="laplacian", gamma=0.35, scale=1.1),
        KernelSpec(
            kind="laplacian",
            gamma=0.4,
            scale=1.3,
            feature_weights=np.array([0.5, 1.5, 2.0, 0.8, 1.1, 0.6, 1.9]),
        ),
    ],
)
def test_exact_shapley_matches_brute_force_2_to_d(kernel: KernelSpec) -> None:
    rng = np.random.default_rng(42)
    n_sv, n_feat = 25, 7
    km = KernelModel(
        support_vectors=rng.normal(0.0, 1.0, size=(n_sv, n_feat)),
        dual_coef=rng.normal(0.0, 0.6, size=(2, n_sv)),
        intercept=np.array([0.2, -0.3]),
        kernel=kernel,
        squeeze_output=False,
    )
    r = rng.normal(0.0, 0.6, size=n_feat)
    x = rng.normal(0.2, 0.8, size=n_feat)
    x[3] = r[3]  # dummy/zero-delta feature must receive exact 0 Shapley value

    got_cpu = ke.explain(km, x, reference=r, method="shapley", backend="cpu")
    expected = _brute_force_shapley(km, x, r)

    # 1. Matches exact 2^D Shapley to machine precision
    np.testing.assert_allclose(got_cpu, expected, rtol=1e-11, atol=1e-11)

    # 2. Exact efficiency (completeness) & dummy axiom
    diff_f = km.predict(x)[0] - km.predict(r)[0]
    np.testing.assert_allclose(got_cpu.sum(axis=1), diff_f, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(got_cpu[:, 3], 0.0, atol=1e-15)

    # 3. Verify batch-parallel (B >= 16), SV-parallel (B < 16), and CuPy GPU parity
    x_batch = rng.normal(0.1, 0.8, size=(20, n_feat))
    r_batch = rng.normal(0.0, 0.5, size=(2, n_feat))
    p_cpu_sm = ke.explain(km, x_batch, reference=r_batch, method="shapley", backend="cpu", batch_size=4)
    p_cpu_big = ke.explain(km, x_batch, reference=r_batch, method="shapley", backend="cpu", batch_size=24)
    np.testing.assert_allclose(p_cpu_sm, p_cpu_big, rtol=1e-11, atol=1e-11)

    if ke.cupy_available():
        p_cp = ke.explain(km, x_batch, reference=r_batch, method="shapley", backend="cupy", batch_size=12)
        np.testing.assert_allclose(p_cp, p_cpu_big, rtol=1e-11, atol=1e-11)
        p_cp_f32 = ke.explain(
            km,
            x_batch,
            reference=r_batch,
            method="shapley",
            backend="cupy",
            dtype="float32",
            batch_size=12,
        )
        np.testing.assert_allclose(p_cp_f32, p_cpu_big, rtol=1e-4, atol=1e-5)


def test_shapley_sklearn_pipeline_and_shap_parity() -> None:
    rng = np.random.default_rng(7)
    x = rng.normal(size=(80, 6))
    y = np.sin(x[:, 0]) + 0.5 * x[:, 1] * x[:, 2] + 0.1 * rng.normal(size=80)
    pipe = make_pipeline(StandardScaler(), SVR(kernel="rbf", C=5.0, gamma=0.3))
    pipe.fit(x[:65], y[:65])

    km = ke.from_sklearn(pipe)
    x_q = x[65:69]
    refs = x[:5]

    got = ke.explain(pipe, x_q, reference=refs, method="shapley", backend="cpu")
    # Exact multi-reference interventional Shapley == mean over reference points
    bf_all = np.stack(
        [np.mean([_brute_force_shapley(km, x_q[i], refs[k])[0] for k in range(len(refs))], axis=0) for i in range(len(x_q))]
    )
    np.testing.assert_allclose(got, bf_all, rtol=1e-11, atol=1e-11)

    # Also verify exact agreement with shap.KernelExplainer when shap is installed (exhaustive 2^6=64)
    shap = pytest.importorskip("shap")
    expl = shap.KernelExplainer(pipe.predict, refs)
    sv_shap = expl.shap_values(x_q, nsamples=2**6, silent=True)
    np.testing.assert_allclose(got, sv_shap, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize(
    "kernel",
    [
        KernelSpec(kind="sigmoid", gamma=0.1, coef0=0.0),
        KernelSpec(kind="matern", length_scale=1.5, nu=1.5),
        KernelSpec(kind="rational_quadratic", length_scale=1.5, alpha=2.0),
    ],
)
def test_shapley_rejects_non_factorizing_kernels_clearly(kernel: KernelSpec) -> None:
    rng = np.random.default_rng(0)
    km = KernelModel(
        support_vectors=rng.normal(size=(10, 4)),
        dual_coef=rng.normal(size=(1, 10)),
        intercept=np.array([0.0]),
        kernel=kernel,
    )
    with pytest.raises(ValueError, match="method='shapley'"):
        ke.explain(km, rng.normal(size=(2, 4)), reference="zero", method="shapley")


def test_shapley_output_link_validation_affine_and_rescale() -> None:
    rng = np.random.default_rng(13)
    n_sv, n_feat = 12, 5
    sv = rng.normal(size=(n_sv, n_feat))
    dc = rng.normal(scale=1.2, size=(2, n_sv))
    b = np.array([0.1, -0.3])
    x = rng.normal(size=n_feat)
    r = rng.normal(size=n_feat)

    # 1. Affine link: exact in space="output"
    y_scale = np.array([2.5, -1.5])
    y_center = np.array([1.0, 0.5])
    km_aff = KernelModel(
        sv,
        dc,
        b,
        KernelSpec(kind="rbf", gamma=0.4),
        output_link=ke.OutputLink(kind="affine", y_scale=y_scale, y_center=y_center),
        squeeze_output=False,
    )
    phi_aff = ke.explain(km_aff, x, reference=r, method="shapley", space="output")
    expected_aff = _brute_force_shapley(km_aff, x, r) * y_scale[:, None]
    np.testing.assert_allclose(phi_aff, expected_aff, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(
        phi_aff.sum(axis=1), km_aff.predict(x)[0] - km_aff.predict(r)[0], rtol=1e-11, atol=1e-11
    )

    # 2. Nonlinear uncoupled link: space="output" raises clearly; space="linear" and "output_rescale" work
    km_sig = KernelModel(
        sv,
        dc[:1],
        b[:1],
        KernelSpec(kind="rbf", gamma=0.4),
        output_link=ke.OutputLink(kind="sigmoid", platt_a=2.0, platt_b=0.1),
        squeeze_output=True,
    )
    with pytest.raises(ValueError, match="output_rescale"):
        ke.explain(km_sig, x, reference=r, method="shapley", space="output")

    phi_lin = ke.explain(km_sig, x, reference=r, method="shapley", space="linear")
    np.testing.assert_allclose(phi_lin, _brute_force_shapley(km_sig, x, r)[0], rtol=1e-11, atol=1e-11)

    phi_res = ke.explain(km_sig, x, reference=r, method="shapley", space="output_rescale")
    mult = float(
        km_sig.output_link.rescale_multiplier(km_sig.predict_linear(x), km_sig.predict_linear(r))[0, 0]
    )
    np.testing.assert_allclose(phi_res, phi_lin * mult, rtol=1e-12, atol=1e-12)
    assert float(phi_res.sum()) == pytest.approx(
        float(km_sig.predict(x)[0] - km_sig.predict(r)[0]), rel=1e-11, abs=1e-11
    )
