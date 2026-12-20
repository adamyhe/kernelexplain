# Changelog

All notable changes to `kernelexplain` will be documented in this file.

## [0.1.1] - 2026-12-20

### Changed
- Upgraded `dinuc_shuffle_numba` to Wilson's loop-erased random walk for exact uniform spanning-arborescence sampling in polynomial time across arbitrary alphabet sizes (including clustered 20-aa proteins).
- Moved `dev` dependencies to PEP 735 `[dependency-groups]` and removed the unused `[sklearn]` optional extra from PyPI package metadata.

## [0.1.0] - 2026-12-20

### Added
- **Exact closed-form and 1D-reduced feature attribution (`explain`, `KernelExplainer`):**
  - Integrated Gradients (`method="ig"`) for all 7 kernel families: `linear`, `poly`, `sigmoid`, `rbf` (overflow-free `erfcx` + small-`γa` Taylor fallback), `laplacian` (`O(D log D)` knot-sweep), `rational_quadratic` (`tan` substitution), and `matern` (`nu ∈ {0.5, 1.5, 2.5}`, `sinh` substitution with exact `kappa <= tol` handling).
  - Exact 1D-reduced output-space IG through nonlinear and coupled `OutputLink`s (`expm1`, `exp`, `sigmoid`, coupled `ovr_sigmoid`, and `custom`), including knot-partitioned quadrature for Laplacian kernels.
  - Distance-space DeepLIFT (`method="deeplift"`) with zero-3D-tensor Laplacian accumulation.
  - Exact polynomial-time interventional Shapley (`method="shapley"`) for `linear`, arbitrary-degree `poly`, `rbf`, and `laplacian` kernels (including ARD feature weights), with explicit `space="linear"` / `space="output_rescale"` validation for nonlinear links.
- **CPU & CUDA GPU backends (`backend="auto" | "cpu" | "cupy"`):**
  - Parallel Numba CPU kernels (`float64`) and fused CuPy CUDA kernels (`float64` and mixed `float32`/`float64` precision with `float64` accumulation).
  - Persistent `KernelExplainer` with chunked support-vector upload, additive `sv_chunk` support for large-SV models, and scoped CuPy TF32 control (`tf32=False` by default).
- **Model IR & Adapters (`KernelModel`, `KernelEnsemble`, `from_sklearn`, `to_kernel_model`):**
  - Unwraps `scikit-learn` `SVC`, `SVR`, `NuSVC`, `NuSVR`, `KernelRidge`, `GaussianProcessRegressor` (including additive `Sum` kernels, ARD, `ConstantKernel`, `WhiteKernel`, `normalize_y=True`), `Pipeline` scalers, `TransformedTargetRegressor`, `CalibratedClassifierCV` (`ensemble=False` and `ensemble=True`), `OneVsRestClassifier`, `BaggingRegressor`/`BaggingClassifier`, `VotingRegressor`/`VotingClassifier(voting="soft")`, and RAPIDS `cuML` SVR/SVC (`CumlArray`/`cuDF`, `multiclass_svm`, `prob_svc`).
- **One-hot sequence attribution & ISM (`explain_sequence`, `ism_sequence`, `dinuc_shuffle`, `uniform_sequence_baseline`):**
  - Single-pass 3-GEMM ISM across all 7 kernel families and arbitrary alphabets, plus Altschul–Erickson dinucleotide shuffling and TF-MoDISco hypothetical scores.
