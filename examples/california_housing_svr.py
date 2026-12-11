"""Real-world large-n_sv regression example: California Housing RBF SVR.

Demonstrates:
- Automatic unwrapping of ``Pipeline(StandardScaler(), TransformedTargetRegressor(SVR, log1p/expm1))``
- Exact output-space completeness through both feature standardization and log1p/expm1 target link
- Scaling on a real ~10,000-SV RBF SVR across CPU (Numba) and CUDA GPU (CuPy) vs unifiedig
"""

from __future__ import annotations

import time
import warnings

import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.datasets import fetch_california_housing
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

import kernelexplain as ke


def main() -> None:
    data = fetch_california_housing()
    x_tr, x_te, y_tr, y_te = train_test_split(
        data.data, data.target, train_size=12000, test_size=1000, random_state=42
    )

    t0 = time.perf_counter()
    model = make_pipeline(
        StandardScaler(),
        TransformedTargetRegressor(
            regressor=SVR(kernel="rbf", C=10.0, epsilon=0.02, gamma="scale"),
            func=np.log1p,
            inverse_func=np.expm1,
        ),
    )
    model.fit(x_tr, y_tr)
    t_fit = time.perf_counter() - t0

    preds_te = model.predict(x_te)
    r2 = float(r2_score(y_te, preds_te))
    n_sv = int(model[-1].regressor_.support_vectors_.shape[0])
    ref = x_tr.mean(axis=0)
    diff_y = preds_te - model.predict(ref[None, :])[0]

    print(
        f"California Housing SVR: fit={t_fit:.2f}s, test R^2={r2:.4f}, "
        f"n_sv={n_sv}, n_test={x_te.shape[0]}"
    )

    # Warmup + time CPU (Numba)
    _ = ke.explain(model, x_te[:16], reference=ref, method="ig", backend="cpu")
    t0 = time.perf_counter()
    phi_cpu = ke.explain(model, x_te, reference=ref, method="ig", backend="cpu")
    t_cpu = (time.perf_counter() - t0) * 1000.0
    err_cpu = float(np.max(np.abs(phi_cpu.sum(axis=1) - diff_y)))
    print(f"\nkernelexplain IG (CPU Numba) : {t_cpu:7.1f} ms | completeness err = {err_cpu:.2e}")

    # Time CuPy CUDA GPU if available
    if ke.cupy_available():
        import cupy as cp

        _ = ke.explain(model, x_te[:16], reference=ref, method="ig", backend="cupy")
        cp.cuda.Stream.null.synchronize()
        t0 = time.perf_counter()
        phi_gpu = ke.explain(model, x_te, reference=ref, method="ig", backend="cupy")
        cp.cuda.Stream.null.synchronize()
        t_gpu = (time.perf_counter() - t0) * 1000.0
        max_diff = float(np.max(np.abs(phi_gpu - phi_cpu)))
        print(
            f"kernelexplain IG (CUDA CuPy) : {t_gpu:7.1f} ms | max |GPU - CPU|  = {max_diff:.2e} "
            f"({t_cpu / t_gpu:.1f}x vs CPU)"
        )

    # Compare against unifiedig on the inner log-space Pipeline (unifiedig doesn't unwrap TTR)
    try:
        import unifiedig

        inner_pipe = make_pipeline(model[0], model[1].regressor_)
        phi_log_ke = ke.explain(model, x_te, reference=ref, method="ig", space="linear", backend="cpu")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            uig = unifiedig.Explainer(inner_pipe, baseline=ref[None, :], n_steps=50)
            _ = uig(x_te[:4])
            t0 = time.perf_counter()
            phi_uig = uig(x_te).values
            t_uig = (time.perf_counter() - t0) * 1000.0
        print(
            f"unifiedig (50 steps, log sp) : {t_uig:7.1f} ms | max |diff vs KE| = "
            f"{np.max(np.abs(phi_uig - phi_log_ke)):.2e} ({t_uig / t_cpu:.1f}x slower than KE CPU)"
        )
    except Exception as exc:  # noqa: BLE001
        print(f"unifiedig skipped ({exc})")

    mean_imp = np.mean(np.abs(phi_cpu), axis=0)
    order = np.argsort(mean_imp)[::-1]
    print("\nFeature importance (mean |attribution| in $100k median house value):")
    for idx in order:
        print(f"  {data.feature_names[idx]:12s}: {mean_imp[idx]:.4f}")


if __name__ == "__main__":
    main()
