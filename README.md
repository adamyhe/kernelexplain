# kernelexplain

**Exact, closed-form, zero-quadrature feature attribution** for kernel Support Vector Machines (`SVC`, `SVR`, `NuSVC`, `NuSVR`), `KernelRidge`, `GaussianProcessRegressor`, RAPIDS `cuML`, and `HarpeSVR`.

Instead of noisy Monte Carlo sampling (`KernelSHAP`) or 100-step numerical Riemann sums (`IntegratedGradients`), `kernelexplain` evaluates the exact path integral and DeepLIFT/ISM attributions analytically in a **single BLAS matrix multiplication**—typically **100–1000× faster** with exact completeness to machine precision (`~1e-14`).

## Features

- **Exact Closed-Form Integrated Gradients (`method="ig"`):**
  - **RBF / Gaussian (including ARD anisotropic length scales):** Exact analytical solution via the scaled complementary error function $\mathrm{erfcx}$ (overflow/underflow-free across all $\gamma$).
  - **Linear / Polynomial / Sigmoid:** Exact closed-form secant multiplier (mathematically identical to straight-line IG).
  - **Laplacian ($L_1$):** Exact piecewise-linear interval integration along the path.
  - **Rational Quadratic & Matérn ($\nu \in \{0.5, 1.5, 2.5\}$):** Exact 1D scalar radial reduction (single `(n_sv, D)` matmul).
- **Exact Single-Step DeepLIFT (`method="deeplift"`):** Closed-form distance-space secant attribution for all 7 kernel families.
- **Exact Polynomial-Time Interventional Shapley (`method="shapley"`):** Zero-variance exact Shapley values (`~1e-15` vs $2^D$ enumeration) for **RBF**, **Laplacian** (including ARD weights), **Linear**, and arbitrary-degree **Polynomial** kernels via the Beta-integral generating-polynomial identity (4-GEMM closed form for cubic; parallel Numba CPU & fused CuPy CUDA).
- **Parallel Numba + BLAS CPU & fused CuPy CUDA GPU acceleration (`backend="auto" | "cpu" | "cupy"`):** Chunked BLAS/cuBLAS GEMMs plus fused Numba CPU and CuPy CUDA kernels for RBF/RQ/Matérn IG and zero-3D-tensor Laplacian DeepLIFT (and `O(D log D)` parallel Numba Laplacian IG).
- **Drop-in `scikit-learn` & `HarpeSVR` adapters:** Automatically unwraps `Pipeline` scalers (`StandardScaler`, `MinMaxScaler`, `RobustScaler`), `TransformedTargetRegressor` (`log1p`/`expm1`, custom links), `CalibratedClassifierCV(..., method="sigmoid", ensemble=False)`, `SVC(probability=True)` Platt scaling, multi-class OvO / `OneVsRestClassifier`, multi-output `KernelRidge`, and `GaussianProcessRegressor` (`normalize_y=True`, `ConstantKernel`, `WhiteKernel`, ARD kernels).
- **Sequence & Categorical Specialization (`explain_sequence`, `ism_sequence`, `dinuc_shuffle`):**
  - Exact single-pass *in silico* mutagenesis (`[N, A, L]`) for **all 7 kernel types** and **any alphabet** (DNA, RNA, 20-aa protein, general categoricals).
  - Exact GkmExplain/DeepLIFT importance & zero-mean hypothetical scores (TF-MoDISco compatible) against `"uniform"`, `"dinuc_shuffle"` (Altschul–Erickson), or WT references.

## Installation

```bash
pip install -e .
pip install -e ".[gpu]"   # optional CuPy CUDA GPU acceleration
pip install -e ".[dev]"   # includes scikit-learn, pytest, ruff
```

## Quickstart

### Tabular / Continuous Models (`sklearn` SVR, SVC, Pipeline, KRR, GPR)

```python
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
import kernelexplain as ke

pipe = make_pipeline(StandardScaler(), SVR(kernel="rbf", C=10.0, gamma=0.2))
pipe.fit(X_train, y_train)

# Exact closed-form Integrated Gradients in raw input space (no Riemann steps!)
phi_ig = ke.explain(pipe, X_test, reference=X_train.mean(axis=0), method="ig")
assert np.allclose(phi_ig.sum(axis=1), pipe.predict(X_test) - pipe.predict(X_train.mean(axis=0)[None]))

# Exact distance-space DeepLIFT or exact interventional Shapley (zero Monte Carlo noise!)
phi_dl = ke.explain(pipe, X_test, reference=X_train[:50], method="deeplift")
phi_shap = ke.explain(pipe, X_test, reference=X_train[:50], method="shapley")
```

### Biological Sequences (DNA / RNA / Protein)

```python
import kernelexplain as ke

# Exact single-pass importance, TF-MoDISco hypotheticals, and ISM for any one-hot kernel model
imp = ke.explain_sequence(seq_svr, ["TTATATAAGGGG"], alphabet="ACGT", mode="importance")
hyp = ke.explain_sequence(seq_svr, ["TTATATAAGGGG"], alphabet="ACGT", mode="hypothetical")
ism = ke.ism_sequence(seq_svr, ["TTATATAAGGGG"], alphabet="ACGT")

# Also works for 20-aa protein models:
prot_ism = ke.ism_sequence(prot_krr, ["MKTAYIAKQR"], alphabet="ACDEFGHIKLMNPQRSTVWY")
```

## Benchmarks & Examples

Measured on an AMD Ryzen 7 9800X3D + NVIDIA RTX 5080 (`float64` across all methods, $D=50$, $n_q=200$ queries, median of post-warmup runs; see [`benchmarks/scaling_benchmark.py`](benchmarks/scaling_benchmark.py) and [`benchmarks/accuracy_and_stiffness.py`](benchmarks/accuracy_and_stiffness.py)):

| $n_{\text{sv}}$ | `kernelexplain` IG CPU | `kernelexplain` IG CUDA | `unifiedig`+`skgrad` (50) | `Captum` CPU (50) | `Captum` CUDA (50) | `SHAP` Kernel (200) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 279 | 57.2 ms | **1.3 ms** | 276.1 ms | 247.1 ms | 142.3 ms | 995 ms |
| 1,100 | 76.8 ms | **1.4 ms** | 1,876.6 ms | 283.9 ms | 156.7 ms | 1,959 ms |
| 4,390 | 87.1 ms | **2.7 ms** | 8,594.0 ms | 561.4 ms | 178.8 ms | 6,382 ms |
| 13,157 | 144.7 ms | **7.0 ms** | 22,841.9 ms | 1,551.3 ms | 270.7 ms | 17,157 ms |

At $n_{\text{sv}} = 13,157$, exact closed-form `kernelexplain` IG is **38.8× faster than 50-step Captum on GPU**, **158× faster than 50-step `unifiedig`+`skgrad` on CPU** (**3,277× on GPU**), and **2,461× faster than `SHAP KernelExplainer`** — while remaining exact to `~1e-14` even on sharp RBF ($\gamma=400$) and kinked Laplacian ($L_1$) kernels where 50-step quadrature incurs `1e-2` error.

For apples-to-apples **exact interventional Shapley values** ([`benchmarks/shapley_vs_shap.py`](benchmarks/shapley_vs_shap.py), $D=30$, $n_q=50$, $n_{\text{sv}}=13,070$), `kernelexplain` (`method="shapley"`) runs in **`187.5 ms` CPU / `89.4 ms` CUDA** vs **`4,845 ms`** for 200-sample `shap.KernelExplainer` (**54× faster**, and **`2.4e-16`** max error vs $2^{10}$ brute-force Shapley compared to `1.2e-3`–`2.0e-2` Monte Carlo noise for SHAP).

![Scaling benchmark](benchmarks/results/scaling_benchmark.png)
![Stiff-gamma accuracy benchmark](benchmarks/results/stiff_gamma_accuracy.png)

Runnable real-world scripts in [`examples/`](examples/):
- [`examples/breast_cancer_svc.py`](examples/breast_cancer_svc.py) — Calibrated RBF SVC pipeline (margin & Platt probability space, `2.2e-14` completeness).
- [`examples/california_housing_svr.py`](examples/california_housing_svr.py) — ~10k-SV RBF SVR with `StandardScaler` + `log1p`/`expm1` target transform (`64.8 ms` CUDA vs `32.6 s` `unifiedig`).
- [`examples/diabetes_gp_and_laplacian.py`](examples/diabetes_gp_and_laplacian.py) — ARD Matérn-1.5 `GaussianProcessRegressor` + exact `O(D log D)` Laplacian `KernelRidge`.
- [`examples/dna_promoter_motifs.py`](examples/dna_promoter_motifs.py) — 40 bp DNA promoter motif recovery (`explain_sequence` + single-pass `ism_sequence`, **65× faster** than brute-force ISM).

## References

- Sundararajan, Taly, & Yan (2017), *Axiomatic Attribution for Deep Networks* (Integrated Gradients).
- Shrikumar, Greenside, & Kundaje (2017), *Learning Important Features Through Propagating Activation Differences* (DeepLIFT).
- Shrikumar et al. (2019), *GkmExplain: fast and accurate interpretation of nonlinear gapped k-mer SVMs*, Bioinformatics.
- Seitz (2022), *Integrated Gradient attribution for Gaussian Processes with non-Gaussian likelihoods*, arXiv:2205.12797.
- Butler, Feng, & Djurić (2024), *Explainable Learning with Gaussian Processes*, arXiv:2403.07072.
