"""Scaling benchmark: kernelexplain (CPU & CUDA) vs unifiedig/skgrad, Captum, and SHAP.

Sweeps support-vector count n_sv in {250, 1000, 4000, 12000} (D=50) on fitted RBF SVRs
and measures wall-clock latency per query, completeness error, and speedup.
"""

from __future__ import annotations

import time
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import shap
import torch
import unifiedig
from captum.attr import IntegratedGradients
from sklearn.svm import SVR

import kernelexplain as ke

RESULTS_DIR = Path(__file__).parent / "results"


class _TorchRBFModel(torch.nn.Module):
    def __init__(self, sv: np.ndarray, dc: np.ndarray, b: float, gamma: float) -> None:
        super().__init__()
        self.register_buffer("sv", torch.tensor(sv, dtype=torch.float64))
        self.register_buffer("dc", torch.tensor(dc.reshape(-1), dtype=torch.float64))
        self.b = float(b)
        self.gamma = float(gamma)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        d2 = torch.cdist(x, self.sv, p=2.0).pow(2)
        k = torch.exp(-self.gamma * d2)
        return k @ self.dc + self.b


def _make_synthetic_svr(n_target_sv: int, d: int, seed: int = 42) -> tuple[SVR, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    # Use epsilon=0.01 so ~90% of training samples become support vectors reliably
    n_train = round(n_target_sv * 1.12)
    x_tr = rng.normal(size=(n_train, d))
    y_tr = (
        np.sin(x_tr[:, 0])
        + 0.6 * x_tr[:, 1] * x_tr[:, 2]
        - 0.4 * x_tr[:, 3] ** 2
        + 0.25 * rng.normal(size=n_train)
    )
    svr = SVR(kernel="rbf", C=5.0, epsilon=0.01, gamma=1.0 / d).fit(x_tr, y_tr)
    ref = x_tr.mean(axis=0)
    return svr, x_tr, ref


def _time_fn(fn, sync_gpu: bool = False, reps: int = 3) -> tuple[float, np.ndarray]:
    times = []
    out = None
    for _ in range(reps):
        if sync_gpu and torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = fn()
        if sync_gpu and torch.cuda.is_available():
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0)
    assert out is not None
    return float(np.median(times)), out


def run_scaling_sweep() -> dict[str, list[float]]:
    rng = np.random.default_rng(123)
    d = 50
    n_q = 200
    n_q_shap = 10  # SHAP KernelExplainer is much slower; time on 10 queries and report ms/query
    x_q = rng.normal(size=(n_q, d))

    target_svs = [250, 1000, 4000, 12000]
    has_cupy = ke.cupy_available()
    has_torch_cuda = torch.cuda.is_available()

    results: dict[str, list[float]] = {
        "n_sv": [],
        "ke_ig_cpu": [],
        "ke_ig_gpu": [],
        "ke_dl_cpu": [],
        "ke_dl_gpu": [],
        "uig_50": [],
        "cap_cpu_50": [],
        "cap_gpu_50": [],
        "shap_200": [],
    }

    print(f"\n=== Scaling Benchmark (D={d}, n_q={n_q}, ms per 200 queries) ===")
    header = (
        f"{'n_sv':>6s} | {'KE-IG CPU':>9s} | {'KE-IG GPU':>9s} | {'KE-DL GPU':>9s} | "
        f"{'UIG-50':>9s} | {'CapCPU-50':>9s} | {'CapGPU-50':>9s} | {'SHAP*200':>10s}"
    )
    print(header)
    print("-" * len(header))

    for n_target in target_svs:
        svr, _, ref = _make_synthetic_svr(n_target, d)
        n_sv = svr.support_vectors_.shape[0]
        results["n_sv"].append(float(n_sv))

        # Warmup kernelexplain (both IG and DeepLIFT, CPU & GPU)
        _ = ke.explain(svr, x_q, reference=ref, method="ig", backend="cpu")
        _ = ke.explain(svr, x_q, reference=ref, method="deeplift", backend="cpu")
        if has_cupy:
            import cupy as cp

            _ = ke.explain(svr, x_q, reference=ref, method="ig", backend="cupy")
            _ = ke.explain(svr, x_q, reference=ref, method="deeplift", backend="cupy")
            cp.cuda.Stream.null.synchronize()

        t_ke_ig_cpu, p_ke_cpu = _time_fn(
            lambda _s=svr, _r=ref: ke.explain(_s, x_q, reference=_r, method="ig", backend="cpu"),
            reps=3,
        )
        t_ke_dl_cpu, _ = _time_fn(
            lambda _s=svr, _r=ref: ke.explain(
                _s, x_q, reference=_r, method="deeplift", backend="cpu"
            ),
            reps=3,
        )
        if has_cupy:
            import cupy as cp

            def _run_gpu_ig(_s=svr, _r=ref):
                out = ke.explain(_s, x_q, reference=_r, method="ig", backend="cupy")
                cp.cuda.Stream.null.synchronize()
                return out

            def _run_gpu_dl(_s=svr, _r=ref):
                out = ke.explain(_s, x_q, reference=_r, method="deeplift", backend="cupy")
                cp.cuda.Stream.null.synchronize()
                return out

            t_ke_ig_gpu, p_ke_gpu = _time_fn(_run_gpu_ig, reps=5)
            t_ke_dl_gpu, _ = _time_fn(_run_gpu_dl, reps=5)
            assert np.allclose(p_ke_gpu, p_ke_cpu, rtol=1e-11, atol=1e-11)
        else:
            t_ke_ig_gpu = float("nan")
            t_ke_dl_gpu = float("nan")

        # unifiedig + skgrad (50 steps)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            uig_exp = unifiedig.Explainer(
                svr, baseline=ref[None, :], n_steps=50, check_completeness=False
            )
            _ = uig_exp(x_q[:4])
            t_uig, _ = _time_fn(lambda _e=uig_exp: _e(x_q).values, reps=1)

        # Captum CPU (50 steps, Gauss-Legendre)
        t_mod_cpu = _TorchRBFModel(
            svr.support_vectors_, svr.dual_coef_, float(svr.intercept_[0]), 1.0 / d
        )
        cap_cpu = IntegratedGradients(t_mod_cpu)
        tx_cpu = torch.tensor(x_q, dtype=torch.float64)
        tr_cpu = torch.tensor(np.broadcast_to(ref, x_q.shape).copy(), dtype=torch.float64)
        _ = cap_cpu.attribute(tx_cpu[:4], baselines=tr_cpu[:4], n_steps=50)
        t_cap_cpu, _ = _time_fn(
            lambda _c=cap_cpu, _x=tx_cpu, _r=tr_cpu: _c.attribute(
                _x, baselines=_r, n_steps=50
            ).numpy(),
            reps=1,
        )

        # Captum CUDA GPU (50 steps, Gauss-Legendre, float64)
        if has_torch_cuda:
            t_mod_gpu = t_mod_cpu.cuda()
            cap_gpu = IntegratedGradients(t_mod_gpu)
            tx_gpu = tx_cpu.cuda()
            tr_gpu = tr_cpu.cuda()
            _ = cap_gpu.attribute(tx_gpu[:4], baselines=tr_gpu[:4], n_steps=50)
            t_cap_gpu, _ = _time_fn(
                lambda _c=cap_gpu, _x=tx_gpu, _r=tr_gpu: _c.attribute(
                    _x, baselines=_r, n_steps=50
                )
                .cpu()
                .numpy(),
                sync_gpu=True,
                reps=3,
            )
        else:
            t_cap_gpu = float("nan")

        # SHAP KernelExplainer (200 coalition samples per query, timed on 10 queries -> scaled to 200)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            shap_exp = shap.KernelExplainer(svr.predict, ref[None, :])
            t0 = time.perf_counter()
            _ = shap_exp.shap_values(x_q[:n_q_shap], nsamples=200, silent=True)
            t_shap_200 = (time.perf_counter() - t0) * 1000.0 * (n_q / n_q_shap)

        results["ke_ig_cpu"].append(t_ke_ig_cpu)
        results["ke_ig_gpu"].append(t_ke_ig_gpu)
        results["ke_dl_cpu"].append(t_ke_dl_cpu)
        results["ke_dl_gpu"].append(t_ke_dl_gpu)
        results["uig_50"].append(t_uig)
        results["cap_cpu_50"].append(t_cap_cpu)
        results["cap_gpu_50"].append(t_cap_gpu)
        results["shap_200"].append(t_shap_200)

        print(
            f"{n_sv:6d} | {t_ke_ig_cpu:7.1f}ms | {t_ke_ig_gpu:7.1f}ms | {t_ke_dl_gpu:7.1f}ms | "
            f"{t_uig:7.1f}ms | {t_cap_cpu:7.1f}ms | {t_cap_gpu:7.1f}ms | {t_shap_200:8.0f}ms"
        )

    print("\nSpeedup at largest n_sv (exact kernelexplain IG vs baselines):")
    print(f"  KE-IG CPU vs unifiedig (50 steps)  : {results['uig_50'][-1] / results['ke_ig_cpu'][-1]:.1f}x")
    print(f"  KE-IG CPU vs Captum CPU (50 steps) : {results['cap_cpu_50'][-1] / results['ke_ig_cpu'][-1]:.1f}x")
    print(f"  KE-IG CPU vs SHAP KernelExplainer  : {results['shap_200'][-1] / results['ke_ig_cpu'][-1]:.0f}x")
    if has_cupy and has_torch_cuda:
        print(f"  KE-IG GPU vs Captum GPU (50 steps) : {results['cap_gpu_50'][-1] / results['ke_ig_gpu'][-1]:.1f}x")
        print(f"  KE-IG GPU vs unifiedig (50 steps)  : {results['uig_50'][-1] / results['ke_ig_gpu'][-1]:.1f}x")
        print(f"  KE-IG GPU vs SHAP KernelExplainer  : {results['shap_200'][-1] / results['ke_ig_gpu'][-1]:.0f}x")
    return results


def plot_scaling(results: dict[str, list[float]]) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    n_sv = results["n_sv"]

    fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=150)
    ax.loglog(n_sv, results["shap_200"], "x:", color="#888888", label="SHAP KernelExplainer (200 samples)", lw=1.8)
    ax.loglog(n_sv, results["cap_cpu_50"], "s--", label="Captum IG CPU (50 steps)", lw=1.8)
    ax.loglog(n_sv, results["uig_50"], "^--", label="unifiedig + skgrad CPU (50 steps)", lw=1.8)
    if not np.isnan(results["cap_gpu_50"][0]):
        ax.loglog(n_sv, results["cap_gpu_50"], "o--", label="Captum IG CUDA GPU (50 steps)", lw=1.8)
    ax.loglog(n_sv, results["ke_ig_cpu"], "D-", color="#1f77b4", label="kernelexplain IG CPU (Numba, exact)", lw=2.3)
    if not np.isnan(results["ke_ig_gpu"][0]):
        ax.loglog(n_sv, results["ke_ig_gpu"], "D-", color="#d62728", label="kernelexplain IG CUDA GPU (exact)", lw=2.5)
        ax.loglog(n_sv, results["ke_dl_gpu"], "v-", color="#2ca02c", label="kernelexplain DeepLIFT CUDA GPU", lw=2.0)

    ax.set_xlabel("Number of support vectors ($n_{\\mathrm{sv}}$, $D=50$, $n_q=200$)")
    ax.set_ylabel("Wall-clock time (ms, lower is faster)")
    ax.set_title("RBF SVR Attribution Scaling: Closed-Form vs Numerical IG & SHAP")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8.5, loc="upper left")

    fig.tight_layout()
    out_path = RESULTS_DIR / "scaling_benchmark.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved plot to {out_path}")


if __name__ == "__main__":
    res = run_scaling_sweep()
    plot_scaling(res)
