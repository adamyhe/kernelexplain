# kernelexplain

**Exact, closed-form, zero-quadrature feature attribution** for kernel Support Vector Machines (`SVC`, `SVR`, `NuSVC`, `NuSVR`), `KernelRidge`, `GaussianProcessRegressor`, RAPIDS `cuML`, and `HarpeSVR`.

Instead of noisy Monte Carlo sampling (`KernelSHAP`) or 100-step numerical Riemann sums (`IntegratedGradients`), `kernelexplain` evaluates the exact path integral and DeepLIFT/ISM attributions analytically in a **single BLAS matrix multiplication**—typically **100–1000× faster** with exact completeness to machine precision (`~1e-14`).

## Features

- **Exact Closed-Form Integrated Gradients (`method="ig"`):**
  - **RBF / Gaussian (including ARD anisotropic length scales):** Exact analytical solution via the scaled complementary error function `scipy.special.erfcx` (overflow/underflow-free across all $\gamma$).
  - **Linear / Polynomial / Sigmoid:** Exact closed-form secant multiplier (mathematically identical to straight-line IG).
  - **Laplacian ($L_1$):** Exact piecewise-linear interval integration along the path.
  - **Rational Quadratic & Matérn ($\nu \in \{0.5, 1.5, 2.5\}$):** Exact 1D scalar radial reduction (single `(n_sv, D)` matmul).
- **Exact Single-Step DeepLIFT (`method="deeplift"`):** Closed-form distance-space secant attribution for all 7 kernel families.
- **Batched CPU BLAS, parallel Numba CPU, & optional CuPy GPU acceleration (`backend="auto" | "numpy" | "numba" | "cupy"`):** Vectorized across queries and background references into chunked BLAS/cuBLAS GEMMs, parallel Numba kernels for RBF/RQ/Matérn/Laplacian IG & L1 DeepLIFT, and 2-call `erfcx` on CPU & GPU.
- **Drop-in `scikit-learn` & `HarpeSVR` adapters:** Automatically unwraps `Pipeline` scalers (`StandardScaler`, `MinMaxScaler`, `RobustScaler`), `TransformedTargetRegressor` (`log1p`/`expm1`, custom links), `SVC(probability=True)` Platt scaling, multi-class OvO / `OneVsRestClassifier`, multi-output `KernelRidge`, and `GaussianProcessRegressor` (`normalize_y=True`, `ConstantKernel`, `WhiteKernel`, ARD kernels).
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

# Exact distance-space DeepLIFT (or average over multiple background samples)
phi_dl = ke.explain(pipe, X_test, reference=X_train[:50], method="deeplift")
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
