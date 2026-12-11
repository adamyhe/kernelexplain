"""Real-world GP & Laplacian KRR example: Diabetes progression dataset.

Demonstrates:
- Exact Integrated Gradients & DeepLIFT for ``GaussianProcessRegressor`` with an
  ARD anisotropic Matérn (nu=1.5) + WhiteKernel and ``normalize_y=True``
- Exact O(D log D) piecewise-linear knot-sweep IG for ``KernelRidge(kernel="laplacian")``
"""

from __future__ import annotations

import time

import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.kernel_ridge import KernelRidge
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import kernelexplain as ke


def main() -> None:
    data = load_diabetes()
    x_tr, x_te, y_tr, y_te = train_test_split(
        data.data, data.target, test_size=0.25, random_state=42
    )
    ref = x_tr.mean(axis=0)

    # 1. GaussianProcessRegressor with ARD Matérn(nu=1.5) + WhiteKernel + normalize_y=True
    ard_kernel = (
        ConstantKernel(1.0, (1e-2, 1e2))
        * Matern(length_scale=np.ones(x_tr.shape[1]), length_scale_bounds=(0.1, 100.0), nu=1.5)
        + WhiteKernel(noise_level=0.2, noise_level_bounds=(1e-3, 10.0))
    )
    gpr_pipe = make_pipeline(
        StandardScaler(),
        GaussianProcessRegressor(kernel=ard_kernel, normalize_y=True, random_state=42),
    )
    gpr_pipe.fit(x_tr, y_tr)
    gpr_r2 = float(r2_score(y_te, gpr_pipe.predict(x_te)))

    _ = ke.explain(gpr_pipe, x_te[:4], reference=ref, method="ig")
    t0 = time.perf_counter()
    phi_gpr = ke.explain(gpr_pipe, x_te, reference=ref, method="ig")
    t_gpr = (time.perf_counter() - t0) * 1000.0
    diff_gpr = gpr_pipe.predict(x_te) - gpr_pipe.predict(ref[None, :])[0]
    err_gpr = float(np.max(np.abs(phi_gpr.sum(axis=1) - diff_gpr)))

    print(f"ARD Matérn-1.5 GPR : test R^2={gpr_r2:.4f} | IG={t_gpr:5.2f} ms | completeness err={err_gpr:.2e}")

    # 2. Laplacian (L1) KernelRidge — exact O(D log D) piecewise-linear knot sweep
    krr_pipe = make_pipeline(StandardScaler(), KernelRidge(alpha=0.5, kernel="laplacian", gamma=0.05))
    krr_pipe.fit(x_tr, y_tr)
    krr_r2 = float(r2_score(y_te, krr_pipe.predict(x_te)))

    _ = ke.explain(krr_pipe, x_te[:4], reference=ref, method="ig")
    t0 = time.perf_counter()
    phi_lap_ig = ke.explain(krr_pipe, x_te, reference=ref, method="ig")
    t_lap_ig = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    phi_lap_dl = ke.explain(krr_pipe, x_te, reference=ref, method="deeplift")
    t_lap_dl = (time.perf_counter() - t0) * 1000.0

    diff_krr = krr_pipe.predict(x_te) - krr_pipe.predict(ref[None, :])[0]
    err_lap_ig = float(np.max(np.abs(phi_lap_ig.sum(axis=1) - diff_krr)))
    err_lap_dl = float(np.max(np.abs(phi_lap_dl.sum(axis=1) - diff_krr)))

    print(
        f"Laplacian KRR (IG) : test R^2={krr_r2:.4f} | IG={t_lap_ig:5.2f} ms | completeness err={err_lap_ig:.2e}"
    )
    print(
        f"Laplacian KRR (DL) : test R^2={krr_r2:.4f} | DL={t_lap_dl:5.2f} ms | completeness err={err_lap_dl:.2e}"
    )

    print("\nTop 5 features (mean |IG attribution|):")
    gpr_imp = np.mean(np.abs(phi_gpr), axis=0)
    krr_imp = np.mean(np.abs(phi_lap_ig), axis=0)
    for idx in np.argsort(gpr_imp)[::-1][:5]:
        print(
            f"  {data.feature_names[idx]:6s}: GPR={gpr_imp[idx]:6.2f} | Laplacian KRR={krr_imp[idx]:6.2f}"
        )


if __name__ == "__main__":
    main()
