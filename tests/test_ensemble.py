"""Exactness and parity tests for KernelEnsemble and sklearn ensemble / additive-GP adapters."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import BaggingRegressor, VotingClassifier, VotingRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import (
    RBF,
    ConstantKernel,
    DotProduct,
    Matern,
    WhiteKernel,
)
from sklearn.kernel_ridge import KernelRidge
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR

import kernelexplain as ke
from kernelexplain import KernelEnsemble, KernelModel, KernelSpec


def _numerical_ig_fn(predict_fn, x: np.ndarray, r: np.ndarray, n_steps: int = 160, eps: float = 1e-6) -> np.ndarray:
    nodes, weights = np.polynomial.legendre.leggauss(n_steps)
    t_grid = 0.5 * (nodes + 1.0)
    w_grid = 0.5 * weights
    delta = x - r
    y0 = np.asarray(predict_fn(x[None, :])).reshape(-1)
    grad_avg = np.zeros((y0.shape[0], x.shape[0]), dtype=np.float64)
    for t, wt in zip(t_grid, w_grid):
        xt = r + t * delta
        for j in range(x.shape[0]):
            xp = xt.copy()
            xm = xt.copy()
            xp[j] += eps
            xm[j] -= eps
            yp = np.asarray(predict_fn(xp[None, :])).reshape(-1)
            ym = np.asarray(predict_fn(xm[None, :])).reshape(-1)
            grad_avg[:, j] += wt * (yp - ym) / (2.0 * eps)
    return grad_avg * delta[None, :]


def _brute_force_shapley_fn(predict_fn, x: np.ndarray, r: np.ndarray) -> np.ndarray:
    n_feat = x.shape[0]
    phi = np.zeros(n_feat, dtype=np.float64)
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
                phi[j] += w * float(predict_fn(z1[None, :])[0] - predict_fn(z0[None, :])[0])
    return phi


def test_calibrated_classifier_cv_ensemble_true_exact_ig_and_pipeline() -> None:
    rng = np.random.default_rng(11)
    x = rng.normal(0.0, 1.0, size=(120, 5))
    y = (x[:, 0] + 0.7 * x[:, 1] - 0.5 * x[:, 2] > 0.0).astype(int)
    x_tr, x_te = x[:95], x[95:103]
    ref = x_tr.mean(axis=0)

    pipe = make_pipeline(
        StandardScaler(),
        CalibratedClassifierCV(
            SVC(kernel="rbf", C=2.0, gamma=0.3), method="sigmoid", cv=3, ensemble=True
        ),
    )
    pipe.fit(x_tr, y[:95])

    ens = ke.from_sklearn(pipe, output="probability")
    assert isinstance(ens, KernelEnsemble)
    assert ens.n_models == 3
    np.testing.assert_allclose(ens.predict(x_te), pipe.predict_proba(x_te)[:, 1], rtol=1e-11, atol=1e-11)

    # Exact output-space IG matches high-order numerical IG on pipe.predict_proba[:, 1]
    phi_ig = ke.explain(pipe, x_te, reference=ref, method="ig", output="probability", backend="cpu")
    expected_0 = _numerical_ig_fn(lambda z: pipe.predict_proba(z)[:, 1], x_te[0], ref)[0]
    np.testing.assert_allclose(phi_ig[0], expected_0, rtol=1e-6, atol=1e-7)

    diff_p = pipe.predict_proba(x_te)[:, 1] - pipe.predict_proba(ref[None, :])[0, 1]
    np.testing.assert_allclose(phi_ig.sum(axis=1), diff_p, rtol=1e-10, atol=1e-10)

    # DeepLIFT completeness holds
    phi_dl = ke.explain(pipe, x_te, reference=ref, method="deeplift", output="probability", backend="cpu")
    np.testing.assert_allclose(phi_dl.sum(axis=1), diff_p, rtol=1e-10, atol=1e-10)

    # Shapley rejects nonlinear output link in space="output", succeeds in "linear" & "output_rescale"
    with pytest.raises(ValueError, match="output_rescale"):
        ke.explain(pipe, x_te[:2], reference=ref, method="shapley", output="probability", space="output")
    phi_sh_res = ke.explain(
        pipe, x_te[:2], reference=ref, method="shapley", output="probability", space="output_rescale"
    )
    np.testing.assert_allclose(phi_sh_res.sum(axis=1), diff_p[:2], rtol=1e-10, atol=1e-10)

    # reference="mean" uses a single shared mean baseline across all ensemble members
    phi_mean = ke.explain(pipe, x_te[:3], reference="mean", method="ig", output="probability")
    assert phi_mean.shape == (3, 5)

    if ke.cupy_available():
        with ke.KernelExplainer(pipe, output="probability", backend="cupy", dtype="float64") as exp:
            phi_gpu = exp.explain(x_te, reference=ref, method="ig")
            np.testing.assert_allclose(phi_gpu, phi_ig, rtol=1e-10, atol=1e-10)


def test_gpr_additive_sum_kernel_exact_ig_and_deeplift() -> None:
    rng = np.random.default_rng(21)
    x = rng.normal(0.0, 1.0, size=(70, 5))
    y = np.sin(x[:, 0]) + 0.5 * x[:, 1] * x[:, 2] - 0.6 * x[:, 3] + 0.1 * rng.normal(size=70)
    x_tr, x_te = x[:55], x[55:62]
    ref = x_tr.mean(axis=0)

    k_sum = (
        ConstantKernel(1.4) * RBF(length_scale=np.array([0.9, 1.4, 1.8, 1.1, 1.5]))
        + ConstantKernel(0.7) * Matern(length_scale=1.3, nu=1.5)
        + DotProduct(sigma_0=0.8)
        + WhiteKernel(noise_level=0.05)
    )
    gpr = GaussianProcessRegressor(kernel=k_sum, optimizer=None, normalize_y=True, alpha=1e-3)
    gpr.fit(x_tr, y[:55])

    ens = ke.from_sklearn(gpr)
    assert isinstance(ens, KernelEnsemble)
    assert ens.n_models == 3
    np.testing.assert_allclose(ens.predict(x_te), gpr.predict(x_te), rtol=1e-10, atol=1e-10)

    phi_ig = ke.explain(gpr, x_te, reference=ref, method="ig", backend="cpu")
    expected_0 = _numerical_ig_fn(gpr.predict, x_te[0], ref)[0]
    np.testing.assert_allclose(phi_ig[0], expected_0, rtol=1e-6, atol=1e-7)

    diff_y = gpr.predict(x_te) - gpr.predict(ref[None, :])[0]
    np.testing.assert_allclose(phi_ig.sum(axis=1), diff_y, rtol=1e-10, atol=1e-10)

    phi_dl = ke.explain(gpr, x_te, reference=ref, method="deeplift", backend="cpu")
    np.testing.assert_allclose(phi_dl.sum(axis=1), diff_y, rtol=1e-10, atol=1e-10)


def test_bagging_and_voting_regressors_exact_ig_and_shapley() -> None:
    rng = np.random.default_rng(31)
    x = rng.normal(0.0, 1.0, size=(85, 5))
    y = np.sin(x[:, 0]) + 0.6 * x[:, 1] * x[:, 2] - 0.5 * x[:, 3] + 0.1 * rng.normal(size=85)
    x_tr, x_te = x[:70], x[70:76]
    ref = x_tr.mean(axis=0)

    # 1. BaggingRegressor(SVR)
    bag = BaggingRegressor(SVR(kernel="rbf", C=3.0, gamma=0.3), n_estimators=4, random_state=0)
    bag.fit(x_tr, y[:70])
    ens_bag = ke.from_sklearn(bag)
    assert isinstance(ens_bag, KernelEnsemble)
    np.testing.assert_allclose(ens_bag.predict(x_te), bag.predict(x_te), rtol=1e-11, atol=1e-11)

    phi_bag_sh = ke.explain(bag, x_te[0], reference=ref, method="shapley", backend="cpu")
    bf_bag = _brute_force_shapley_fn(bag.predict, x_te[0], ref)
    np.testing.assert_allclose(phi_bag_sh, bf_bag, rtol=1e-11, atol=1e-11)

    # Feature-subsampled BaggingRegressor must raise clearly
    bag_sub = BaggingRegressor(SVR(kernel="rbf", gamma=0.3), n_estimators=3, max_features=0.6, random_state=0)
    bag_sub.fit(x_tr, y[:70])
    with pytest.raises(ValueError, match="max_features"):
        ke.from_sklearn(bag_sub)

    # 2. Weighted heterogeneous VotingRegressor + TransformedTargetRegressor(StandardScaler)
    vot = VotingRegressor(
        [
            ("rbf", SVR(kernel="rbf", C=3.0, gamma=0.3)),
            ("poly", SVR(kernel="poly", degree=3, coef0=1.0, gamma=0.2)),
            ("lap", KernelRidge(alpha=1.0, kernel="laplacian", gamma=0.25)),
        ],
        weights=[0.5, 0.3, 0.2],
    )
    ttr = TransformedTargetRegressor(regressor=vot, transformer=StandardScaler())
    ttr.fit(x_tr, y[:70] * 3.0 + 10.0)

    ens_ttr = ke.from_sklearn(ttr)
    assert isinstance(ens_ttr, KernelEnsemble)
    np.testing.assert_allclose(ens_ttr.predict(x_te), ttr.predict(x_te), rtol=1e-11, atol=1e-11)

    phi_sh = ke.explain(ttr, x_te[0], reference=ref, method="shapley", backend="cpu")
    bf_ttr = _brute_force_shapley_fn(ttr.predict, x_te[0], ref)
    np.testing.assert_allclose(phi_sh, bf_ttr, rtol=1e-11, atol=1e-11)

    phi_ig = ke.explain(ttr, x_te, reference=ref, method="ig", backend="cpu")
    np.testing.assert_allclose(
        phi_ig.sum(axis=1), ttr.predict(x_te) - ttr.predict(ref[None, :])[0], rtol=1e-10, atol=1e-10
    )


def test_voting_classifier_soft_binary_multiclass_and_hard_rejection() -> None:
    rng = np.random.default_rng(41)
    x = rng.normal(0.0, 1.0, size=(130, 4))
    y_bin = (x[:, 0] + 0.6 * x[:, 1] > 0.0).astype(int)
    y_mc = np.digitize(x[:, 0] + 0.6 * x[:, 1], [-0.4, 0.4])
    x_tr, x_te = x[:105], x[105:111]
    ref = x_tr.mean(axis=0)

    # Hard voting raises clearly
    vc_hard = VotingClassifier(
        [("c1", SVC(kernel="rbf", gamma=0.3)), ("c2", SVC(kernel="linear"))], voting="hard"
    ).fit(x_tr, y_bin[:105])
    with pytest.raises(ValueError, match="voting='soft'"):
        ke.from_sklearn(vc_hard)

    # Binary soft voting (nested ensemble: CalibratedClassifierCV(ensemble=True) inside VotingClassifier)
    vc_bin = VotingClassifier(
        [
            (
                "c1",
                CalibratedClassifierCV(
                    SVC(kernel="rbf", C=2.0, gamma=0.3), method="sigmoid", cv=2, ensemble=True
                ),
            ),
            (
                "c2",
                CalibratedClassifierCV(
                    SVC(kernel="poly", degree=2, gamma=0.2), method="sigmoid", ensemble=False
                ),
            ),
        ],
        voting="soft",
        weights=[2.0, 1.0],
    ).fit(x_tr, y_bin[:105])
    ens_bin = ke.from_sklearn(vc_bin, output="probability")
    assert isinstance(ens_bin, KernelEnsemble)
    assert ens_bin.n_models == 3  # flattened 2 + 1
    np.testing.assert_allclose(
        ens_bin.predict(x_te), vc_bin.predict_proba(x_te)[:, 1], rtol=1e-11, atol=1e-11
    )
    phi_bin = ke.explain(vc_bin, x_te, reference=ref, method="ig", output="probability")
    diff_bin = vc_bin.predict_proba(x_te)[:, 1] - vc_bin.predict_proba(ref[None, :])[0, 1]
    np.testing.assert_allclose(phi_bin.sum(axis=1), diff_bin, rtol=1e-10, atol=1e-10)

    # Multiclass soft voting wrapping OneVsRestClassifier(CalibratedClassifierCV)
    vc_mc = VotingClassifier(
        [
            (
                "m1",
                OneVsRestClassifier(
                    CalibratedClassifierCV(
                        SVC(kernel="rbf", C=2.0, gamma=0.3), method="sigmoid", ensemble=False
                    )
                ),
            ),
            (
                "m2",
                OneVsRestClassifier(
                    CalibratedClassifierCV(
                        SVC(kernel="poly", degree=2, gamma=0.2), method="sigmoid", ensemble=False
                    )
                ),
            ),
        ],
        voting="soft",
        weights=[0.6, 0.4],
    ).fit(x_tr, y_mc[:105])
    ens_mc = ke.from_sklearn(vc_mc, output="probability")
    np.testing.assert_allclose(
        ens_mc.predict(x_te), vc_mc.predict_proba(x_te), rtol=1e-11, atol=1e-11
    )
    phi_mc = ke.explain(vc_mc, x_te[:3], reference=ref, method="ig", output="probability")
    diff_mc = vc_mc.predict_proba(x_te[:3]) - vc_mc.predict_proba(ref[None, :])
    np.testing.assert_allclose(phi_mc.sum(axis=2), diff_mc, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(phi_mc.sum(axis=1), 0.0, atol=1e-10)


def test_sequence_kernel_ensemble_ism_and_explain() -> None:
    rng = np.random.default_rng(51)
    seq_len = 8
    models = []
    for kspec in (
        KernelSpec(kind="rbf", gamma=0.15),
        KernelSpec(kind="laplacian", gamma=0.12),
    ):
        sv_codes = rng.integers(0, 4, size=(25, seq_len), dtype=np.uint8)
        models.append(
            KernelModel(
                support_vectors=ke.onehot_encode_sequence(sv_codes, alphabet="ACGT"),
                dual_coef=rng.normal(0.0, 0.4, size=(1, 25)),
                intercept=np.array([0.1]),
                kernel=kspec,
            )
        )
    ens = KernelEnsemble(models=tuple(models), weights=np.array([0.6, 0.4]), intercept=np.array([0.2]))
    seqs = ["TTATATAA", "CCTCAGTC"]

    # 1. Exact single-pass ISM vs brute force
    ism = ke.ism_sequence(ens, seqs, alphabet="ACGT")
    base_score = float(ens.predict(ke.onehot_encode_sequence([seqs[0]], alphabet="ACGT"))[0])
    bf_ism = np.zeros((4, seq_len), dtype=np.float64)
    for p in range(seq_len):
        for b_idx, ch in enumerate("ACGT"):
            mut = seqs[0][:p] + ch + seqs[0][p + 1 :]
            bf_ism[b_idx, p] = (
                float(ens.predict(ke.onehot_encode_sequence([mut], alphabet="ACGT"))[0]) - base_score
            )
    np.testing.assert_allclose(ism[0], bf_ism, rtol=1e-10, atol=1e-10)

    # 2. Uniform baseline completeness & zero-mean hypotheticals
    base = float(ke.uniform_sequence_baseline(ens, alphabet="ACGT"))
    preds = ens.predict(ke.onehot_encode_sequence(seqs, alphabet="ACGT"))
    imp = ke.explain_sequence(ens, seqs, alphabet="ACGT", mode="importance", reference="uniform")
    hyp = ke.explain_sequence(ens, seqs, alphabet="ACGT", mode="hypothetical", reference="uniform")
    np.testing.assert_allclose(imp.sum(axis=(1, 2)), preds - base, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(hyp.mean(axis=1), 0.0, atol=1e-12)

    # 3. Dinucleotide shuffle completeness (shared shuffles across ensemble members)
    shufs = ke.dinuc_shuffle(seqs, alphabet="ACGT", n_shuffles=5, random_state=7)
    ref_means = np.array(
        [ens.predict(ke.onehot_encode_sequence(shufs[i], alphabet="ACGT")).mean() for i in range(2)]
    )
    imp_shuf = ke.explain_sequence(
        ens, seqs, alphabet="ACGT", mode="importance", reference="dinuc_shuffle", n_shuffles=5, random_state=7
    )
    np.testing.assert_allclose(imp_shuf.sum(axis=(1, 2)), preds - ref_means, rtol=1e-10, atol=1e-10)

    if ke.cupy_available():
        np.testing.assert_allclose(
            ke.ism_sequence(ens, seqs, alphabet="ACGT", backend="cupy"), ism, rtol=1e-11, atol=1e-11
        )
        np.testing.assert_allclose(
            ke.explain_sequence(ens, seqs, alphabet="ACGT", mode="hypothetical", backend="cupy"),
            hyp,
            rtol=1e-11,
            atol=1e-11,
        )
