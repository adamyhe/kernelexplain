# kernelexplain

**Exact, closed-form, and 1D-reduced feature attribution** for kernel Support Vector Machines (`SVC`, `SVR`, `NuSVC`, `NuSVR`), `KernelRidge`, `GaussianProcessRegressor`, RAPIDS `cuML`, and kernel ensembles.

Instead of noisy Monte Carlo sampling (`KernelSHAP`) or 100-step numerical Riemann sums (`IntegratedGradients`), `kernelexplain` evaluates exact path integrals, DeepLIFT, interventional Shapley values, and single-pass ISM analytically in batched BLAS/cuBLAS matrix multiplications—typically **100–1000× faster** with exact completeness to machine precision (`~1e-14`).

## Features

- **Exact Closed-Form & 1D-Reduced Integrated Gradients (`method="ig"`):**
  - **RBF / Gaussian (including ARD anisotropic length scales):** Exact analytical solution via the scaled complementary error function `erfcx` (overflow/underflow-free across all `γ`).
  - **Linear / Polynomial / Sigmoid:** Exact closed-form secant multiplier (mathematically identical to straight-line IG).
  - **Laplacian (L₁):** Exact `O(D log D)` piecewise-linear knot-sweep integration along the path.
  - **Rational Quadratic & Matérn (ν ∈ {0.5, 1.5, 2.5}):** Exact 1D substituted radial reduction (`tan` / `sinh`) with FTC-exact completeness (`w1 = (k_x - k_r) / a + t* w0`) and a single `(n_sv, D)` matmul.
  - **Nonlinear & Coupled Output Links:** True output-space IG (`∫₀¹ J(f(t)) ∇f(t) dt`) via 1D scalar quadrature (including Platt sigmoid, `expm1`/`exp`, and coupled row-normalized `ovr_sigmoid`).
- **Exact Single-Step DeepLIFT (`method="deeplift"`):** Closed-form distance-space secant attribution for all 7 kernel families (zero-3D-tensor Laplacian accumulation).
- **Exact Polynomial-Time Interventional Shapley (`method="shapley"`):** Zero-variance exact Shapley values (`~1e-15` vs `2^D` enumeration) for **RBF**, **Laplacian** (including ARD weights), **Linear**, and arbitrary-degree **Polynomial** kernels via the Beta-integral generating-polynomial identity (4-GEMM closed form for cubic; parallel Numba CPU & fused CuPy CUDA).
- **Large-Scale CPU & GPU Execution (`KernelExplainer`):**
  - Persistent device-resident weights, additive `sv_chunk` support-vector chunking for models with 100k–1M+ support vectors, and scoped CuPy TF32 control (`tf32=False` by default).
  - Parallel Numba + BLAS CPU (`float64`) and fused CuPy CUDA GPU (`float64` or mixed `float32`/`float64` with `float64` accumulation).
- **Drop-in `scikit-learn`, `cuML`, & Ensemble Adapters (`from_sklearn`, `KernelEnsemble`):**
  - Automatically unwraps `Pipeline` scalers (`StandardScaler`, `MinMaxScaler`, `RobustScaler`), `TransformedTargetRegressor` (`log1p`/`expm1`, custom links), `CalibratedClassifierCV` (`ensemble=False` and `ensemble=True`), `SVC(probability=True)`, multi-class OvO / `OneVsRestClassifier`, multi-output `KernelRidge`, `GaussianProcessRegressor` (additive `Sum` kernels, ARD, `ConstantKernel`, `WhiteKernel`, `normalize_y=True`), `BaggingRegressor`/`BaggingClassifier`, `VotingRegressor`/`VotingClassifier(voting="soft")`, and `cuML` SVR/SVC (`CumlArray`/`cuDF`, `multiclass_svm`, `prob_svc`).
- **Sequence & Categorical Specialization (`explain_sequence`, `ism_sequence`, `dinuc_shuffle`):**
  - Exact single-pass *in silico* mutagenesis (`[N, A, L]`) for **all 7 kernel types** and **any alphabet** (DNA, RNA, 20-aa protein, general categoricals).
  - Exact DeepLIFT/IG importance & zero-mean hypothetical scores (TF-MoDISco compatible) against `"uniform"`, `"dinuc_shuffle"` (Altschul–Erickson), or WT references.

## Installation

```bash
pip install kernelexplain
pip install "kernelexplain[sklearn]"  # optional scikit-learn adapter support
pip install "kernelexplain[gpu]"      # optional CuPy CUDA 12 GPU acceleration (Linux)
```

For local development:

```bash
pip install -e ".[dev]"
```

## Quickstart

### Tabular / Continuous Models (`sklearn` SVR, SVC, Pipeline, KRR, GPR, Ensembles)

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
assert np.allclose(
    phi_ig.sum(axis=1),
    pipe.predict(X_test) - pipe.predict(X_train.mean(axis=0)[None]),
)

# Exact distance-space DeepLIFT or exact interventional Shapley (zero Monte Carlo noise!)
phi_dl = ke.explain(pipe, X_test, reference=X_train[:50], method="deeplift")
phi_shap = ke.explain(pipe, X_test, reference=X_train[:50], method="shapley")

# Reuse device-resident weights across many batches (e.g., large-SV models on GPU)
with ke.KernelExplainer(pipe, backend="auto", dtype="auto") as explainer:
    phi_batch = explainer.explain(X_test, reference=X_train.mean(axis=0), method="ig")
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

Measured on an AMD Ryzen 7 9800X3D + NVIDIA RTX 5080 (`float64` across all methods, `D = 50`, `n_q = 200` queries, median of post-warmup runs; see [`benchmarks/scaling_benchmark.py`](https://github.com/adamyhe/kernelexplain/blob/main/benchmarks/scaling_benchmark.py) and [`benchmarks/accuracy_and_stiffness.py`](https://github.com/adamyhe/kernelexplain/blob/main/benchmarks/accuracy_and_stiffness.py)):

| `n_sv` | `kernelexplain` IG CPU | `kernelexplain` IG CUDA | `unifiedig`+`skgrad` (50) | `Captum` CPU (50) | `Captum` CUDA (50) | `SHAP` Kernel (200) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 279 | 57.2 ms | **1.3 ms** | 276.1 ms | 247.1 ms | 142.3 ms | 995 ms |
| 1,100 | 76.8 ms | **1.4 ms** | 1,876.6 ms | 283.9 ms | 156.7 ms | 1,959 ms |
| 4,390 | 87.1 ms | **2.7 ms** | 8,594.0 ms | 561.4 ms | 178.8 ms | 6,382 ms |
| 13,157 | 144.7 ms | **7.0 ms** | 22,841.9 ms | 1,551.3 ms | 270.7 ms | 17,157 ms |

At `n_sv = 13,157`, exact closed-form `kernelexplain` IG is **38.8× faster than 50-step Captum on GPU**, **158× faster than 50-step `unifiedig`+`skgrad` on CPU** (**3,277× on GPU**), and **2,461× faster than `SHAP KernelExplainer`** — while remaining exact to `~1e-14` even on sharp RBF (`γ = 400`) and kinked Laplacian (L₁) kernels where 50-step quadrature incurs `1e-2` error.

For apples-to-apples **exact interventional Shapley values** ([`benchmarks/shapley_vs_shap.py`](https://github.com/adamyhe/kernelexplain/blob/main/benchmarks/shapley_vs_shap.py), `D = 30`, `n_q = 50`, `n_sv = 13,070`), `kernelexplain` (`method="shapley"`) runs in **`187.5 ms` CPU / `89.4 ms` CUDA** vs **`4,845 ms`** for 200-sample `shap.KernelExplainer` (**54× faster**, and **`2.4e-16`** max error vs `2^10` brute-force Shapley compared to `1.2e-3`–`2.0e-2` Monte Carlo noise for SHAP).

![Scaling benchmark](https://raw.githubusercontent.com/adamyhe/kernelexplain/main/benchmarks/results/scaling_benchmark.png)
![Stiff-gamma accuracy benchmark](https://raw.githubusercontent.com/adamyhe/kernelexplain/main/benchmarks/results/stiff_gamma_accuracy.png)

Executed example notebooks with figures in [`examples/`](https://github.com/adamyhe/kernelexplain/tree/main/examples):
- [`examples/01_method_comparison_and_or_xor.ipynb`](https://github.com/adamyhe/kernelexplain/blob/main/examples/01_method_comparison_and_or_xor.ipynb) — Comparison of **IG vs. DeepLIFT vs. Exact Shapley vs. ISM vs. Grad×Input** on 2D `OR`/`AND`/`XOR` gates, an asymmetric 2-SV RBF landscape, a 6-feature clinical tabular saturation + synergy model (`3-way OR` biomarkers + `2-way AND` drug toxicity), and redundant vs. cooperative DNA motifs.
- [`examples/02_breast_cancer_svc.ipynb`](https://github.com/adamyhe/kernelexplain/blob/main/examples/02_breast_cancer_svc.ipynb) — Calibrated RBF SVC pipeline (margin & Platt probability space, `2.2e-14` completeness, beeswarm plot, plus a malignant tumor saturation case study where ISM drops by >1,200× and Grad×Input by >4,700×).
- [`examples/03_california_housing_svr.ipynb`](https://github.com/adamyhe/kernelexplain/blob/main/examples/03_california_housing_svr.ipynb) — ~10k-SV RBF SVR with `StandardScaler` + `log1p`/`expm1` target transform (`62 ms` CUDA vs `22.7 s` `unifiedig`), California coastal location attribution map, and income dependence plot.
- [`examples/04_diabetes_gp_and_laplacian.ipynb`](https://github.com/adamyhe/kernelexplain/blob/main/examples/04_diabetes_gp_and_laplacian.ipynb) — ARD Matérn-1.5 `GaussianProcessRegressor` (ARD `1/ℓ_j` vs. exact IG) + exact `O(D log D)` Laplacian `KernelRidge` (IG, DeepLIFT, & Shapley).
- [`examples/05_dna_promoter_motifs.ipynb`](https://github.com/adamyhe/kernelexplain/blob/main/examples/05_dna_promoter_motifs.ipynb) — 40 bp DNA promoter motif recovery (`explain_sequence` uniform & 20× `dinuc_shuffle`, full `[4×40]` single-pass `ism_sequence` heatmap, and TF-MoDISco hypothetical matrix).

## References

- Sundararajan, Taly, & Yan (2017), *Axiomatic Attribution for Deep Networks* (Integrated Gradients).
- Shrikumar, Greenside, & Kundaje (2017), *Learning Important Features Through Propagating Activation Differences* (DeepLIFT).
- Shrikumar et al. (2019), *GkmExplain: fast and accurate interpretation of nonlinear gapped k-mer SVMs*, Bioinformatics.
- Seitz (2022), *Integrated Gradient attribution for Gaussian Processes with non-Gaussian likelihoods*, arXiv:2205.12797.
- Butler, Feng, & Djurić (2024), *Explainable Learning with Gaussian Processes*, arXiv:2403.07072.
