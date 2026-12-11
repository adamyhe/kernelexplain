"""Real-world classification example: Breast Cancer Wisconsin RBF SVC Pipeline.

Demonstrates:
- Automatic unwrapping of ``CalibratedClassifierCV(Pipeline(StandardScaler(), SVC(kernel="rbf")),
  method="sigmoid", ensemble=False)``
- Exact completeness (~1e-14) in both decision-margin space and calibrated probability space
- Speed and accuracy comparison against ``unifiedig`` (skgrad) and ``shap.KernelExplainer``
"""

from __future__ import annotations

import time
import warnings

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import kernelexplain as ke


def main() -> None:
    data = load_breast_cancer()
    x_tr, x_te, y_tr, y_te = train_test_split(
        data.data, data.target, test_size=0.25, random_state=42, stratify=data.target
    )

    base_pipe = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=3.0))
    cal_model = CalibratedClassifierCV(base_pipe, method="sigmoid", ensemble=False)
    cal_model.fit(x_tr, y_tr)
    fitted_pipe = cal_model.calibrated_classifiers_[0].estimator

    acc = float(cal_model.score(x_te, y_te))
    n_sv = int(fitted_pipe[-1].support_vectors_.shape[0])
    ref = x_tr.mean(axis=0)
    print(f"Breast Cancer RBF-SVC: test accuracy={acc:.4f}, n_sv={n_sv}, n_test={x_te.shape[0]}")

    # 1. Closed-form IG in decision-margin space (exact completeness)
    _ = ke.explain(cal_model, x_te[:4], reference=ref, method="ig", output="margin")
    t0 = time.perf_counter()
    phi_margin = ke.explain(cal_model, x_te, reference=ref, method="ig", output="margin")
    t_ke_margin = (time.perf_counter() - t0) * 1000.0
    diff_margin = fitted_pipe.decision_function(x_te) - fitted_pipe.decision_function(ref[None, :])[0]
    err_margin = float(np.max(np.abs(phi_margin.sum(axis=1) - diff_margin)))

    # 2. Closed-form IG + Platt sigmoid link in probability space (exact output completeness)
    t0 = time.perf_counter()
    phi_prob = ke.explain(cal_model, x_te, reference=ref, method="ig", output="probability")
    t_ke_prob = (time.perf_counter() - t0) * 1000.0
    diff_prob = cal_model.predict_proba(x_te)[:, 1] - cal_model.predict_proba(ref[None, :])[0, 1]
    err_prob = float(np.max(np.abs(phi_prob.sum(axis=1) - diff_prob)))

    print(f"\nkernelexplain (margin)      : {t_ke_margin:6.2f} ms | completeness err = {err_margin:.2e}")
    print(f"kernelexplain (probability) : {t_ke_prob:6.2f} ms | completeness err = {err_prob:.2e}")

    # Optional comparison against unifiedig + skgrad (margin space)
    try:
        import unifiedig

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            uig = unifiedig.Explainer(fitted_pipe, baseline=ref[None, :], n_steps=100)
            _ = uig(x_te[:4])
            t0 = time.perf_counter()
            phi_uig = uig(x_te).values
            t_uig = (time.perf_counter() - t0) * 1000.0
        diff_uig = float(np.max(np.abs(phi_uig - phi_margin)))
        print(
            f"unifiedig (100 steps)       : {t_uig:6.2f} ms | max |diff vs KE| = {diff_uig:.2e} "
            f"({t_uig / t_ke_margin:.1f}x slower)"
        )
    except Exception as exc:  # noqa: BLE001
        print(f"unifiedig skipped ({exc})")

    # Optional comparison against SHAP KernelExplainer (probability space, first 20 samples)
    try:
        import shap

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            expl = shap.KernelExplainer(lambda z: cal_model.predict_proba(z)[:, 1], ref[None, :])
            t0 = time.perf_counter()
            sv_shap = expl.shap_values(x_te[:20], nsamples=200, silent=True)
            t_shap = (time.perf_counter() - t0) * 1000.0 * (x_te.shape[0] / 20.0)
        corr = float(
            np.corrcoef(np.abs(phi_prob[:20]).mean(axis=0), np.abs(sv_shap).mean(axis=0))[0, 1]
        )
        print(
            f"SHAP KernelExplainer (est.) : {t_shap:6.1f} ms | mean |attr| corr = {corr:.4f} "
            f"({t_shap / t_ke_prob:.0f}x slower)"
        )
    except Exception as exc:  # noqa: BLE001
        print(f"SHAP skipped ({exc})")

    # Print top 5 global features by mean |attribution| in probability space
    mean_imp = np.mean(np.abs(phi_prob), axis=0)
    top5 = np.argsort(mean_imp)[::-1][:5]
    print("\nTop 5 features by mean |P(benign) attribution|:")
    for rank, idx in enumerate(top5, 1):
        print(f"  {rank}. {data.feature_names[idx]:28s}: {mean_imp[idx]:.4f}")


if __name__ == "__main__":
    main()
