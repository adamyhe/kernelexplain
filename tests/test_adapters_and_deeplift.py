"""Tests for scikit-learn adapters (SVR, SVC, KRR, GPR, Pipelines, TransformedTargetRegressor)."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import TransformedTargetRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import (
    RBF,
    ConstantKernel,
    DotProduct,
    Matern,
    RationalQuadratic,
    WhiteKernel,
)
from sklearn.kernel_ridge import KernelRidge
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler
from sklearn.svm import SVC, SVR, NuSVC, NuSVR

import kernelexplain as ke


def _make_reg_data(n: int = 100, d: int = 6, seed: int = 0):
    rng = np.random.default_rng(seed)
    x = rng.normal(2.0, 1.5, size=(n, d))
    y = np.sin(x[:, 0]) + 0.5 * x[:, 1] * x[:, 2] - 0.8 * x[:, 3] + rng.normal(0, 0.1, n)
    return x, y


@pytest.mark.parametrize("kernel", ["linear", "rbf", "poly", "sigmoid"])
@pytest.mark.parametrize("method", ["ig", "deeplift"])
def test_sklearn_svr_and_nusvr_exact_completeness(kernel: str, method: str) -> None:
    x, y = _make_reg_data()
    for est in [
        SVR(kernel=kernel, C=5.0, gamma="scale", degree=3, coef0=0.5),
        NuSVR(kernel=kernel, C=5.0, nu=0.5, gamma="scale", degree=3, coef0=0.5),
    ]:
        est.fit(x[:80], y[:80])
        km = ke.from_sklearn(est)
        x_te = x[80:90]
        np.testing.assert_allclose(km.predict(x_te), est.predict(x_te), rtol=1e-11, atol=1e-11)

        ref = x[:80].mean(axis=0)
        phi = ke.explain(est, x_te, reference=ref, method=method)
        expected_delta = est.predict(x_te) - est.predict(ref[None, :])[0]
        np.testing.assert_allclose(phi.sum(axis=1), expected_delta, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("scaler_cls", [StandardScaler, MinMaxScaler, RobustScaler])
def test_sklearn_pipeline_scaler_folding(scaler_cls) -> None:
    x, y = _make_reg_data()
    pipe = make_pipeline(scaler_cls(), SVR(kernel="rbf", C=10.0, gamma=0.2))
    pipe.fit(x[:80], y[:80])
    km = ke.from_sklearn(pipe)
    x_te = x[80:90]
    np.testing.assert_allclose(km.predict(x_te), pipe.predict(x_te), rtol=1e-11, atol=1e-11)

    bg = x[:10]
    for method in ("ig", "deeplift"):
        phi = ke.explain(pipe, x_te, reference=bg, method=method)
        expected = pipe.predict(x_te) - pipe.predict(bg).mean()
        np.testing.assert_allclose(phi.sum(axis=1), expected, rtol=1e-10, atol=1e-10)


def test_sklearn_svc_binary_margin_probability_and_multiclass() -> None:
    rng = np.random.default_rng(7)
    x = rng.normal(0.0, 1.0, size=(120, 5))
    y_bin = (x[:, 0] + 0.8 * x[:, 1] - 0.5 * x[:, 2] > 0.0).astype(int)

    svc = SVC(kernel="rbf", C=3.0, gamma=0.3, probability=True, random_state=42)
    svc.fit(x[:90], y_bin[:90])
    x_te = x[90:100]
    ref = x[:90].mean(axis=0)

    # Margin mode
    km_m = ke.from_sklearn(svc, output="margin")
    np.testing.assert_allclose(km_m.predict(x_te), svc.decision_function(x_te), rtol=1e-11, atol=1e-11)
    phi_m = ke.explain(svc, x_te, reference=ref, method="ig", output="margin")
    np.testing.assert_allclose(
        phi_m.sum(axis=1),
        svc.decision_function(x_te) - svc.decision_function(ref[None, :])[0],
        rtol=1e-10,
        atol=1e-10,
    )

    # Platt-scaled probability mode
    km_p = ke.from_sklearn(svc, output="probability")
    np.testing.assert_allclose(km_p.predict(x_te), svc.predict_proba(x_te)[:, 1], rtol=1e-2, atol=1e-4)
    phi_p = ke.explain(svc, x_te, reference=ref, method="ig", output="probability")
    np.testing.assert_allclose(
        phi_p.sum(axis=1),
        km_p.predict(x_te) - km_p.predict(ref[None, :])[0],
        rtol=1e-10,
        atol=1e-10,
    )

    # NuSVC binary
    nusvc = NuSVC(kernel="poly", degree=2, coef0=1.0, gamma=0.2)
    nusvc.fit(x[:90], y_bin[:90])
    phi_nu = ke.explain(nusvc, x_te, reference=ref, method="ig")
    np.testing.assert_allclose(
        phi_nu.sum(axis=1),
        nusvc.decision_function(x_te) - nusvc.decision_function(ref[None, :])[0],
        rtol=1e-10,
        atol=1e-10,
    )

    # Multi-class OvO SVC (3 classes -> 3 pairwise decision functions)
    y_mc = np.digitize(x[:, 0] + x[:, 1], [-0.5, 0.5])
    svc_mc = SVC(kernel="rbf", C=2.0, gamma=0.3, decision_function_shape="ovo")
    svc_mc.fit(x[:90], y_mc[:90])
    km_mc = ke.from_sklearn(svc_mc)
    np.testing.assert_allclose(km_mc.predict(x_te), svc_mc.decision_function(x_te), rtol=1e-11, atol=1e-11)
    phi_mc = ke.explain(svc_mc, x_te, reference=ref, method="ig")
    assert phi_mc.shape == (10, 3, 5)
    np.testing.assert_allclose(
        phi_mc.sum(axis=2),
        svc_mc.decision_function(x_te) - svc_mc.decision_function(ref[None, :]),
        rtol=1e-10,
        atol=1e-10,
    )

    # OneVsRestClassifier(SVC)
    ovr = OneVsRestClassifier(SVC(kernel="rbf", C=2.0, gamma=0.3))
    ovr.fit(x[:90], y_mc[:90])
    km_ovr = ke.from_sklearn(ovr)
    np.testing.assert_allclose(km_ovr.predict(x_te), ovr.decision_function(x_te), rtol=1e-11, atol=1e-11)
    phi_ovr = ke.explain(ovr, x_te, reference=ref, method="ig")
    np.testing.assert_allclose(
        phi_ovr.sum(axis=2),
        ovr.decision_function(x_te) - ovr.decision_function(ref[None, :]),
        rtol=1e-10,
        atol=1e-10,
    )


@pytest.mark.parametrize("kernel", ["linear", "rbf", "laplacian", "poly", "sigmoid"])
def test_sklearn_kernel_ridge_single_and_multi_output(kernel: str) -> None:
    x, y = _make_reg_data()
    y_multi = np.column_stack([y, -0.5 * y + 1.0])
    krr = KernelRidge(alpha=1.0, kernel=kernel, gamma=0.2, degree=2, coef0=0.5)
    krr.fit(x[:80], y_multi[:80])
    x_te = x[80:88]
    ref = x[:80].mean(axis=0)

    km = ke.from_sklearn(krr)
    np.testing.assert_allclose(km.predict(x_te), krr.predict(x_te), rtol=1e-11, atol=1e-11)

    for method in ("ig", "deeplift"):
        phi = ke.explain(krr, x_te, reference=ref, method=method)
        assert phi.shape == (8, 2, 6)
        np.testing.assert_allclose(
            phi.sum(axis=2), krr.predict(x_te) - krr.predict(ref[None, :]), rtol=1e-10, atol=1e-10
        )


@pytest.mark.parametrize(
    "gp_kernel",
    [
        ConstantKernel(2.0) * RBF(length_scale=1.5) + WhiteKernel(noise_level=0.1),
        ConstantKernel(1.5) * RBF(length_scale=np.array([0.8, 1.5, 2.0, 1.2, 0.9, 1.8])),
        ConstantKernel(1.2) * Matern(length_scale=1.5, nu=1.5) + WhiteKernel(0.05),
        ConstantKernel(1.2) * Matern(length_scale=np.array([1.0, 2.0, 1.5, 1.2, 0.8, 1.4]), nu=2.5),
        ConstantKernel(1.0) * RationalQuadratic(length_scale=1.3, alpha=2.0),
        DotProduct(sigma_0=1.2) + WhiteKernel(0.1),
    ],
)
def test_sklearn_gaussian_process_regressor(gp_kernel) -> None:
    x, y = _make_reg_data(n=70, d=6, seed=3)
    gpr = GaussianProcessRegressor(kernel=gp_kernel, optimizer=None, normalize_y=True, alpha=1e-3)
    gpr.fit(x[:55], y[:55])
    x_te = x[55:62]
    ref = x[:55].mean(axis=0)

    km = ke.from_sklearn(gpr)
    np.testing.assert_allclose(km.predict(x_te), gpr.predict(x_te), rtol=1e-10, atol=1e-10)

    for method in ("ig", "deeplift"):
        phi = ke.explain(gpr, x_te, reference=ref, method=method)
        expected = gpr.predict(x_te) - gpr.predict(ref[None, :])[0]
        np.testing.assert_allclose(phi.sum(axis=1), expected, rtol=1e-9, atol=1e-9)


def test_transformed_target_regressor_log1p_completeness() -> None:
    x, y = _make_reg_data()
    y_pos = np.expm1(np.maximum(y + 1.5, 0.0))
    ttr = TransformedTargetRegressor(
        regressor=SVR(kernel="rbf", C=5.0, gamma=0.15),
        func=np.log1p,
        inverse_func=np.expm1,
    )
    ttr.fit(x[:80], y_pos[:80])
    x_te = x[80:88]
    ref = x[:10]  # 10 shared background samples

    km = ke.from_sklearn(ttr)
    np.testing.assert_allclose(km.predict(x_te), ttr.predict(x_te), rtol=1e-11, atol=1e-11)

    phi = ke.explain(ttr, x_te, reference=ref, method="ig", space="output")
    expected = ttr.predict(x_te) - ttr.predict(ref).mean()
    np.testing.assert_allclose(phi.sum(axis=1), expected, rtol=1e-10, atol=1e-10)


def test_calibrated_classifier_cv_sigmoid_exact_probability_completeness() -> None:
    x, y = _make_reg_data(n=100, d=6, seed=11)
    y_bin = (y > np.median(y)).astype(int)
    pipe = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=2.0, gamma=0.2))
    cal = CalibratedClassifierCV(pipe, method="sigmoid", ensemble=False)
    cal.fit(x[:80], y_bin[:80])

    x_te = x[80:90]
    ref = x[:80].mean(axis=0)
    km = ke.from_sklearn(cal, output="probability")
    np.testing.assert_allclose(km.predict(x_te), cal.predict_proba(x_te)[:, 1], rtol=1e-11, atol=1e-11)

    phi = ke.explain(cal, x_te, reference=ref, method="ig", output="probability")
    diff_p = cal.predict_proba(x_te)[:, 1] - cal.predict_proba(ref[None, :])[0, 1]
    np.testing.assert_allclose(phi.sum(axis=1), diff_p, rtol=1e-11, atol=1e-11)


def test_one_vs_rest_probability_multiclass_multilabel_and_binary() -> None:
    rng = np.random.default_rng(29)
    x = rng.normal(0.0, 1.0, size=(150, 5))
    x_tr, x_te = x[:120], x[120:130]
    ref = x_tr.mean(axis=0)

    # 1. Single-label multiclass OvR with CalibratedClassifierCV (exact row-normalized probabilities)
    y_mc = np.digitize(x[:, 0] + 0.7 * x[:, 1], [-0.4, 0.4])
    ovr_cal = OneVsRestClassifier(
        CalibratedClassifierCV(
            SVC(kernel="rbf", C=2.0, gamma=0.3), method="sigmoid", ensemble=False
        )
    )
    ovr_cal.fit(x_tr, y_mc[:120])
    km_cal = ke.from_sklearn(ovr_cal, output="probability")
    assert km_cal.output_link.kind == "ovr_sigmoid"
    np.testing.assert_allclose(
        km_cal.predict(x_te), ovr_cal.predict_proba(x_te), rtol=1e-11, atol=1e-11
    )

    phi_ig = ke.explain(ovr_cal, x_te, reference=ref, method="ig", output="probability")
    diff_p = ovr_cal.predict_proba(x_te) - ovr_cal.predict_proba(ref[None, :])
    np.testing.assert_allclose(phi_ig.sum(axis=2), diff_p, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(phi_ig.sum(axis=1), 0.0, atol=1e-10)

    # Coupled link rejects elementwise DeepLIFT/Shapley in space="output", allows space="linear"
    with pytest.raises(ValueError, match="ovr_sigmoid"):
        ke.explain(ovr_cal, x_te, reference=ref, method="deeplift", output="probability")
    with pytest.raises(ValueError, match="linear/affine"):
        ke.explain(ovr_cal, x_te, reference=ref, method="shapley", output="probability")
    phi_lin_shap = ke.explain(
        ovr_cal, x_te[:2], reference=ref, method="shapley", space="linear", output="probability"
    )
    np.testing.assert_allclose(
        phi_lin_shap.sum(axis=2),
        km_cal.predict_linear(x_te[:2]) - km_cal.predict_linear(ref[None, :]),
        rtol=1e-10,
        atol=1e-10,
    )

    # 2. Single-label multiclass OvR with SVC(probability=True) (previously had ~0.34 error!)
    ovr_svc = OneVsRestClassifier(
        SVC(kernel="rbf", C=2.0, gamma=0.3, probability=True, random_state=42)
    )
    ovr_svc.fit(x_tr, y_mc[:120])
    km_svc = ke.from_sklearn(ovr_svc, output="probability")
    np.testing.assert_allclose(
        km_svc.predict(x_te), ovr_svc.predict_proba(x_te), rtol=2e-2, atol=1e-2
    )

    # 3. Multilabel OvR: independent per-class sigmoids (NOT row-normalized)
    y_ml = np.column_stack(
        [(x[:, 0] + x[:, 1] > 0.0).astype(int), (x[:, 2] - x[:, 3] > 0.2).astype(int)]
    )
    ovr_ml = OneVsRestClassifier(
        CalibratedClassifierCV(
            SVC(kernel="rbf", C=2.0, gamma=0.3), method="sigmoid", ensemble=False
        )
    )
    ovr_ml.fit(x_tr, y_ml[:120])
    km_ml = ke.from_sklearn(ovr_ml, output="probability")
    assert km_ml.output_link.kind == "sigmoid"
    np.testing.assert_allclose(
        km_ml.predict(x_te), ovr_ml.predict_proba(x_te), rtol=1e-11, atol=1e-11
    )
    for m in ("ig", "deeplift"):
        phi_ml = ke.explain(ovr_ml, x_te, reference=ref, method=m, output="probability")
        np.testing.assert_allclose(
            phi_ml.sum(axis=2),
            ovr_ml.predict_proba(x_te) - ovr_ml.predict_proba(ref[None, :]),
            rtol=1e-10,
            atol=1e-10,
        )

    # 4. Binary OvR (1 underlying estimator, 2-column predict_proba [1-p, p])
    y_bin = (x[:, 0] + 0.5 * x[:, 1] > 0.0).astype(int)
    ovr_bin = OneVsRestClassifier(
        CalibratedClassifierCV(
            SVC(kernel="rbf", C=2.0, gamma=0.3), method="sigmoid", ensemble=False
        )
    )
    ovr_bin.fit(x_tr, y_bin[:120])
    km_bin = ke.from_sklearn(ovr_bin, output="probability")
    np.testing.assert_allclose(
        km_bin.predict(x_te), ovr_bin.predict_proba(x_te), rtol=1e-11, atol=1e-11
    )
    phi_bin = ke.explain(ovr_bin, x_te, reference=ref, method="ig", output="probability")
    np.testing.assert_allclose(
        phi_bin.sum(axis=2),
        ovr_bin.predict_proba(x_te) - ovr_bin.predict_proba(ref[None, :]),
        rtol=1e-10,
        atol=1e-10,
    )


def test_transformed_target_regressor_multioutput_standard_scaler() -> None:
    x, y = _make_reg_data()
    y_multi = np.column_stack([2.0 * y + 5.0, -3.0 * y - 2.0])
    ttr = TransformedTargetRegressor(
        regressor=KernelRidge(alpha=1.0, kernel="rbf", gamma=0.2),
        transformer=StandardScaler(),
    )
    ttr.fit(x[:80], y_multi[:80])
    x_te = x[80:86]
    ref = x[:80].mean(axis=0)

    km = ke.from_sklearn(ttr)
    np.testing.assert_allclose(km.predict(x_te), ttr.predict(x_te), rtol=1e-11, atol=1e-11)
    for m in ("ig", "deeplift", "shapley"):
        phi = ke.explain(ttr, x_te, reference=ref, method=m, space="output")
        np.testing.assert_allclose(
            phi.sum(axis=2), ttr.predict(x_te) - ttr.predict(ref[None, :]), rtol=1e-10, atol=1e-10
        )


def test_cuml_like_svr_and_svc_adapters() -> None:
    class _MockCumlArray:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = arr

        def to_output(self, fmt: str) -> np.ndarray:
            assert fmt == "numpy"
            return self._arr

    class _MockCuDFSeries:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = arr

        def to_numpy(self) -> np.ndarray:
            return self._arr

    class SVR:
        def __init__(self, sv: np.ndarray, dc: np.ndarray, b: np.ndarray, gamma_val: float) -> None:
            self.kernel = "rbf"
            self.gamma = "scale"
            self._gamma_val = gamma_val
            self.support_vectors_ = _MockCumlArray(sv)
            self.dual_coef_ = _MockCumlArray(dc)
            self.intercept_ = _MockCuDFSeries(b)

    class SVC:
        def __init__(
            self,
            sv: np.ndarray | None = None,
            dc: np.ndarray | None = None,
            b: np.ndarray | None = None,
            gamma_val: float = 0.25,
            classes: np.ndarray | None = None,
            multiclass_svm=None,
            probability: bool = False,
            prob_svc=None,
        ) -> None:
            self.kernel = "rbf"
            self.gamma = "auto"
            self._gamma_val = gamma_val
            self.support_vectors_ = _MockCumlArray(sv) if sv is not None else None
            self.dual_coef_ = _MockCumlArray(dc) if dc is not None else None
            self.intercept_ = _MockCuDFSeries(b) if b is not None else None
            self.classes_ = _MockCuDFSeries(classes) if classes is not None else None
            self.multiclass_svm = multiclass_svm
            self.probability = probability
            self.prob_svc = prob_svc

    class _MockMulticlassWrapper:
        def __init__(self, estimators) -> None:
            self.multiclass_estimator = type("_Inner", (), {"estimators_": estimators})()

    rng = np.random.default_rng(71)
    sv = rng.normal(size=(20, 4)).astype(np.float32)
    dc = rng.normal(size=(1, 20)).astype(np.float32)
    b = np.array([0.15], dtype=np.float32)
    x = rng.normal(size=(6, 4))
    ref = np.zeros(4)

    # 1. cuML SVR with gamma="scale" -> _gamma_val, float32 SV preserved
    cuml_svr = SVR(sv, dc, b, gamma_val=0.35)
    km = ke.from_sklearn(cuml_svr)
    assert km.sv_dtype == np.float32
    assert km.kernel.gamma == pytest.approx(0.35)
    phi = ke.explain(cuml_svr, x, reference=ref, method="ig", backend="cpu")
    np.testing.assert_allclose(
        phi.sum(axis=1), km.predict(x) - km.predict(ref[None, :])[0], rtol=1e-6, atol=1e-6
    )

    # 2. cuML multiclass SVC via multiclass_svm (3 binary OvO sub-estimators)
    subs = [
        SVC(
            sv=rng.normal(size=(10, 4)).astype(np.float32),
            dc=rng.normal(size=(1, 10)).astype(np.float32),
            b=np.array([0.1 * k], dtype=np.float32),
            gamma_val=0.35,
        )
        for k in range(3)
    ]
    cuml_mc = SVC(
        classes=np.array([0, 1, 2]),
        multiclass_svm=_MockMulticlassWrapper(subs),
    )
    km_mc = ke.from_sklearn(cuml_mc, output="margin")
    assert km_mc.n_outputs == 3
    assert km_mc.n_support == 30
    assert km_mc.sv_dtype == np.float32
    phi_mc = ke.explain(cuml_mc, x, reference=ref, method="ig", backend="cpu")
    np.testing.assert_allclose(
        phi_mc.sum(axis=2), km_mc.predict(x) - km_mc.predict(ref[None, :]), rtol=1e-6, atol=1e-6
    )

    # 3. cuML SVC(probability=True) without probA_/probB_ raises a clear error
    cuml_prob_missing = SVC(sv=sv, dc=dc, b=b, gamma_val=0.35, classes=np.array([0, 1]), probability=True)
    with pytest.raises(ValueError, match="probA_"):
        ke.from_sklearn(cuml_prob_missing, output="probability")
