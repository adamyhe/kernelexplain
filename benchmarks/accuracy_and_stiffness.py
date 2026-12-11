"""Accuracy and stiff-regime comparison: kernelexplain vs unifiedig/skgrad vs Captum.

Demonstrates two things:
1. On smooth/moderate kernels, kernelexplain's closed-form IG matches converged
   numerical IG (unifiedig+skgrad, Captum) to machine precision (~1e-14).
2. On sharp (high-gamma) RBF kernels and kinked Laplacian (L1) kernels, fixed-step
   numerical quadrature (50-200 steps) degrades by orders of magnitude while
   kernelexplain remains exact (~1e-14) in a single pass.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import unifiedig
from captum.attr import IntegratedGradients
from sklearn.svm import SVR

import kernelexplain as ke
from kernelexplain import KernelModel, KernelSpec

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


class _TorchLaplacianModel(torch.nn.Module):
    def __init__(self, sv: np.ndarray, dc: np.ndarray, b: float, gamma: float) -> None:
        super().__init__()
        self.register_buffer("sv", torch.tensor(sv, dtype=torch.float64))
        self.register_buffer("dc", torch.tensor(dc.reshape(-1), dtype=torch.float64))
        self.b = float(b)
        self.gamma = float(gamma)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        d1 = torch.cdist(x, self.sv, p=1.0)
        k = torch.exp(-self.gamma * d1)
        return k @ self.dc + self.b


def _exact_rbf_gl600(
    sv: np.ndarray, dc: np.ndarray, gamma: float, x: np.ndarray, r: np.ndarray
) -> np.ndarray:
    """High-order 600-point Gauss-Legendre reference using exact analytic RBF gradient."""
    nodes, weights = np.polynomial.legendre.leggauss(600)
    ts = 0.5 * (nodes + 1.0)
    ws = 0.5 * weights
    delta = x - r
    grad_avg = np.zeros_like(x)
    dc_1d = dc.reshape(-1)
    for t, w in zip(ts, ws):
        xt = r + t * delta
        diff = xt[:, None, :] - sv[None, :, :]  # (N, S, D)
        d2 = np.sum(diff * diff, axis=2)
        k = np.exp(-gamma * d2)
        g = (-2.0 * gamma) * np.einsum("ns,s,nsd->nd", k, dc_1d, diff)
        grad_avg += w * g
    return grad_avg * delta


def run_rbf_stiffness_sweep() -> dict[str, list[float]]:
    rng = np.random.default_rng(42)
    # 3D geometry where chords from reference -> query pass directly across sharp RBF peaks
    n_tr, n_feat, n_q = 200, 3, 32
    x_tr = rng.uniform(-1.5, 1.5, size=(n_tr, n_feat))
    y_tr = np.sin(2.0 * x_tr[:, 0]) + 0.5 * np.cos(2.0 * x_tr[:, 1]) * x_tr[:, 2] + 0.1 * rng.normal(size=n_tr)
    x_q = rng.uniform(-1.4, 1.4, size=(n_q, n_feat))
    ref = np.zeros(n_feat)

    gammas = [1e-2, 1e-1, 1.0, 5.0, 25.0, 100.0, 400.0]
    metrics: dict[str, list[float]] = {
        "gamma": gammas,
        "ke_cpu_err": [],
        "ke_cpu_comp": [],
        "ke_gpu_err": [],
        "uig_50_err": [],
        "uig_50_comp": [],
        "uig_200_err": [],
        "cap_gl50_err": [],
        "cap_gl50_comp": [],
        "cap_rm50_err": [],
        "cap_rm50_comp": [],
    }

    print("\n=== Part A: RBF IG Accuracy & Completeness vs Kernel Sharpness (gamma) ===")
    header = (
        f"{'gamma':>7s} | {'KE-CPU err':>10s} | {'KE-CPU cmp':>10s} | "
        f"{'UIG-50 err':>10s} | {'UIG-200':>10s} | {'CapGL-50':>10s} | {'CapRM-50':>10s}"
    )
    print(header)
    print("-" * len(header))

    for g in gammas:
        svr = SVR(kernel="rbf", C=5.0, gamma=g).fit(x_tr, y_tr)
        sv = svr.support_vectors_
        dc = svr.dual_coef_.reshape(-1)
        b = float(svr.intercept_[0])
        diff_f = svr.predict(x_q) - svr.predict(ref[None, :])[0]

        gt = _exact_rbf_gl600(sv, dc, g, x_q, np.broadcast_to(ref, x_q.shape))

        # 1. kernelexplain CPU & GPU
        p_ke_cpu = ke.explain(svr, x_q, reference=ref, method="ig", backend="cpu")
        err_ke = float(np.max(np.abs(p_ke_cpu - gt)))
        cmp_ke = float(np.max(np.abs(p_ke_cpu.sum(axis=1) - diff_f)))
        metrics["ke_cpu_err"].append(max(err_ke, 1e-16))
        metrics["ke_cpu_comp"].append(max(cmp_ke, 1e-16))

        if ke.cupy_available():
            p_ke_gpu = ke.explain(svr, x_q, reference=ref, method="ig", backend="cupy")
            metrics["ke_gpu_err"].append(max(float(np.max(np.abs(p_ke_gpu - gt))), 1e-16))
        else:
            metrics["ke_gpu_err"].append(float("nan"))

        # 2. unifiedig + skgrad (50 & 200 steps)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            p_u50 = unifiedig.Explainer(
                svr, baseline=ref[None, :], n_steps=50, check_completeness=False
            )(x_q).values
            p_u200 = unifiedig.Explainer(
                svr, baseline=ref[None, :], n_steps=200, check_completeness=False
            )(x_q).values
        err_u50 = float(np.max(np.abs(p_u50 - gt)))
        cmp_u50 = float(np.max(np.abs(p_u50.sum(axis=1) - diff_f)))
        err_u200 = float(np.max(np.abs(p_u200 - gt)))
        metrics["uig_50_err"].append(max(err_u50, 1e-16))
        metrics["uig_50_comp"].append(max(cmp_u50, 1e-16))
        metrics["uig_200_err"].append(max(err_u200, 1e-16))

        # 3. Captum IntegratedGradients (Gauss-Legendre 50 & Riemann midpoint 50)
        t_mod = _TorchRBFModel(sv, dc, b, g)
        ig_cap = IntegratedGradients(t_mod)
        tx = torch.tensor(x_q, dtype=torch.float64)
        tr = torch.tensor(np.broadcast_to(ref, x_q.shape).copy(), dtype=torch.float64)
        p_cgl = ig_cap.attribute(tx, baselines=tr, n_steps=50, method="gausslegendre").numpy()
        p_crm = ig_cap.attribute(tx, baselines=tr, n_steps=50, method="riemann_middle").numpy()
        err_cgl = float(np.max(np.abs(p_cgl - gt)))
        cmp_cgl = float(np.max(np.abs(p_cgl.sum(axis=1) - diff_f)))
        err_crm = float(np.max(np.abs(p_crm - gt)))
        cmp_crm = float(np.max(np.abs(p_crm.sum(axis=1) - diff_f)))
        metrics["cap_gl50_err"].append(max(err_cgl, 1e-16))
        metrics["cap_gl50_comp"].append(max(cmp_cgl, 1e-16))
        metrics["cap_rm50_err"].append(max(err_crm, 1e-16))
        metrics["cap_rm50_comp"].append(max(cmp_crm, 1e-16))

        print(
            f"{g:7.3g} | {err_ke:10.2e} | {cmp_ke:10.2e} | "
            f"{err_u50:10.2e} | {err_u200:10.2e} | {err_cgl:10.2e} | {err_crm:10.2e}"
        )

    return metrics


def run_laplacian_kink_check() -> None:
    rng = np.random.default_rng(7)
    n_sv, n_feat, n_q = 150, 12, 24
    sv = rng.normal(size=(n_sv, n_feat))
    dc = rng.normal(scale=0.5, size=(1, n_sv))
    b = np.array([0.2])
    gamma = 0.25
    km = KernelModel(
        support_vectors=sv,
        dual_coef=dc,
        intercept=b,
        kernel=KernelSpec(kind="laplacian", gamma=gamma),
    )
    x_q = rng.normal(size=(n_q, n_feat))
    ref = np.zeros(n_feat)
    diff_f = km.predict(x_q) - km.predict(ref[None, :])[0]

    p_ke = ke.explain(km, x_q, reference=ref, method="ig", backend="cpu")
    cmp_ke = float(np.max(np.abs(p_ke.sum(axis=1) - diff_f)))

    t_mod = _TorchLaplacianModel(sv, dc, float(b[0]), gamma)
    ig_cap = IntegratedGradients(t_mod)
    tx = torch.tensor(x_q, dtype=torch.float64)
    tr = torch.zeros_like(tx)

    print("\n=== Part B: Laplacian (L1) Kinked Path Integral (Exact Knot Sweep vs Captum) ===")
    print(f"kernelexplain (exact O(D log D)) : completeness err = {cmp_ke:.2e}")
    for n_steps in (50, 200, 1000):
        p_cap = ig_cap.attribute(tx, baselines=tr, n_steps=n_steps, method="riemann_middle").numpy()
        err_vs_ke = float(np.max(np.abs(p_cap - p_ke)))
        cmp_cap = float(np.max(np.abs(p_cap.sum(axis=1) - diff_f)))
        print(
            f"Captum Riemann ({n_steps:4d} steps)       : "
            f"max |diff vs exact| = {err_vs_ke:.2e} | completeness err = {cmp_cap:.2e}"
        )


def plot_stiffness(metrics: dict[str, list[float]]) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    gammas = metrics["gamma"]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), dpi=150)

    ax = axes[0]
    ax.loglog(gammas, metrics["cap_rm50_err"], "o--", label="Captum Riemann (50 steps)", lw=1.8)
    ax.loglog(gammas, metrics["cap_gl50_err"], "s--", label="Captum Gauss-Legendre (50 steps)", lw=1.8)
    ax.loglog(gammas, metrics["uig_50_err"], "^--", label="unifiedig+skgrad (50 steps)", lw=1.8)
    ax.loglog(gammas, metrics["uig_200_err"], "v:", label="unifiedig+skgrad (200 steps)", lw=1.6)
    ax.loglog(gammas, metrics["ke_cpu_err"], "D-", color="#111111", label="kernelexplain (closed-form)", lw=2.4)
    ax.set_xlabel(r"RBF sharpness $\gamma$")
    ax.set_ylabel("Max |attribution error| vs 600-pt GL")
    ax.set_title("Attribution Error vs RBF Sharpness")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1]
    ax.loglog(gammas, metrics["cap_rm50_comp"], "o--", label="Captum Riemann (50 steps)", lw=1.8)
    ax.loglog(gammas, metrics["cap_gl50_comp"], "s--", label="Captum Gauss-Legendre (50 steps)", lw=1.8)
    ax.loglog(gammas, metrics["uig_50_comp"], "^--", label="unifiedig+skgrad (50 steps)", lw=1.8)
    ax.loglog(gammas, metrics["ke_cpu_comp"], "D-", color="#111111", label="kernelexplain (closed-form)", lw=2.4)
    ax.set_xlabel(r"RBF sharpness $\gamma$")
    ax.set_ylabel(r"Max completeness error $|\sum_j \phi_j - (f(x) - f(r))|$")
    ax.set_title("Completeness Axiom Error vs RBF Sharpness")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)

    fig.tight_layout()
    out_path = RESULTS_DIR / "stiff_gamma_accuracy.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved plot to {out_path}")


if __name__ == "__main__":
    m = run_rbf_stiffness_sweep()
    run_laplacian_kink_check()
    plot_stiffness(m)
