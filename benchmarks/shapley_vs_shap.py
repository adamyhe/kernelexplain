"""Exact Interventional Shapley benchmark: kernelexplain vs shap.KernelExplainer.

Unlike IG vs SHAP (which compute different axioms on nonlinear models), this compares
the **exact same mathematical quantity** (interventional Shapley values) on fitted RBF SVRs:
1. Exactness: kernelexplain matches 2^D brute-force Shapley to ~1e-15, while
   shap.KernelExplainer has Monte Carlo sampling error.
2. Scaling: kernelexplain (CPU Numba & CUDA CuPy) vs shap.KernelExplainer across
   n_sv in {250, 1000, 4000, 12000} (D=30, n_q=50).
"""

from __future__ import annotations

import itertools
import math
import time
import warnings

import numpy as np
import shap
from sklearn.svm import SVR

import kernelexplain as ke


def _brute_force_shapley(predict_fn, x: np.ndarray, r: np.ndarray) -> np.ndarray:
    d = x.shape[0]
    phi = np.zeros(d, dtype=np.float64)
    for j in range(d):
        others = [k for k in range(d) if k != j]
        for size in range(d):
            w = math.factorial(size) * math.factorial(d - 1 - size) / math.factorial(d)
            for subset in itertools.combinations(others, size):
                z0 = r.copy()
                for idx in subset:
                    z0[idx] = x[idx]
                z1 = z0.copy()
                z1[j] = x[j]
                phi[j] += w * float(predict_fn(z1[None, :])[0] - predict_fn(z0[None, :])[0])
    return phi


def main() -> None:
    rng = np.random.default_rng(42)

    # Part 1: Exactness vs brute-force 2^10 Shapley
    d_ex = 10
    x_tr = rng.normal(size=(150, d_ex))
    y_tr = np.sin(x_tr[:, 0]) + 0.5 * x_tr[:, 1] * x_tr[:, 2] + 0.1 * rng.normal(size=150)
    svr_ex = SVR(kernel="rbf", C=5.0, gamma=0.2).fit(x_tr, y_tr)
    x_one = rng.normal(size=d_ex)
    ref_one = x_tr.mean(axis=0)

    bf = _brute_force_shapley(svr_ex.predict, x_one, ref_one)
    p_ke = ke.explain(svr_ex, x_one, reference=ref_one, method="shapley", backend="cpu")

    print("=== Part 1: Exactness vs 2^10 Brute-Force Interventional Shapley (D=10 RBF SVR) ===")
    print(f"kernelexplain (exact)              : max |err| = {np.max(np.abs(p_ke - bf)):.2e}")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        expl = shap.KernelExplainer(svr_ex.predict, ref_one[None, :])
        for nsamp in (100, 300, 1000):
            sv_s = expl.shap_values(x_one[None, :], nsamples=nsamp, silent=True)[0]
            print(f"shap.KernelExplainer (ns={nsamp:4d})     : max |err| = {np.max(np.abs(sv_s - bf)):.2e}")

    # Part 2: Scaling across n_sv (D=30, n_q=50)
    d = 30
    n_q = 50
    n_q_shap = 10
    x_q = rng.normal(size=(n_q, d))
    has_cupy = ke.cupy_available()

    print(f"\n=== Part 2: Interventional Shapley Scaling (D={d}, n_q={n_q}, ms per 50 queries) ===")
    header = f"{'n_sv':>6s} | {'KE-Shap CPU':>11s} | {'KE-Shap GPU':>11s} | {'SHAP (200)*':>11s} | {'GPU vs SHAP':>11s}"
    print(header)
    print("-" * len(header))

    for n_target in (250, 1000, 4000, 12000):
        n_tr = round(n_target * 1.12)
        xt = rng.normal(size=(n_tr, d))
        yt = np.sin(xt[:, 0]) + 0.5 * xt[:, 1] * xt[:, 2] + 0.2 * rng.normal(size=n_tr)
        svr = SVR(kernel="rbf", C=5.0, epsilon=0.01, gamma=1.0 / d).fit(xt, yt)
        ref = xt.mean(axis=0)
        n_sv = svr.support_vectors_.shape[0]

        _ = ke.explain(svr, x_q[:16], reference=ref, method="shapley", backend="cpu")
        t0 = time.perf_counter()
        p_cpu = ke.explain(svr, x_q, reference=ref, method="shapley", backend="cpu")
        t_cpu = (time.perf_counter() - t0) * 1000.0

        if has_cupy:
            import cupy as cp

            _ = ke.explain(svr, x_q[:16], reference=ref, method="shapley", backend="cupy")
            cp.cuda.Stream.null.synchronize()
            t0 = time.perf_counter()
            p_gpu = ke.explain(svr, x_q, reference=ref, method="shapley", backend="cupy")
            cp.cuda.Stream.null.synchronize()
            t_gpu = (time.perf_counter() - t0) * 1000.0
            assert np.allclose(p_gpu, p_cpu, rtol=1e-11, atol=1e-11)
        else:
            t_gpu = float("nan")

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            s_exp = shap.KernelExplainer(svr.predict, ref[None, :])
            t0 = time.perf_counter()
            _ = s_exp.shap_values(x_q[:n_q_shap], nsamples=200, silent=True)
            t_shap = (time.perf_counter() - t0) * 1000.0 * (n_q / n_q_shap)

        speedup = t_shap / t_gpu if has_cupy else t_shap / t_cpu
        print(f"{n_sv:6d} | {t_cpu:9.1f}ms | {t_gpu:9.1f}ms | {t_shap:9.1f}ms | {speedup:10.1f}x")


if __name__ == "__main__":
    main()
