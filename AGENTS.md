# AGENTS.md

Guidance for coding agents working in `kernelexplain`.

## Overview

`kernelexplain` provides exact, closed-form, and 1D-reduced feature attribution (`ig`, `deeplift`, `shapley`) plus single-pass sequence attribution/ISM for kernel machines (`SVC`, `SVR`, `NuSVC`, `NuSVR`, `KernelRidge`, `GaussianProcessRegressor`, `cuML`, and direct `KernelModel` IR).

Keep `kernelexplain` domain-agnostic: it owns feature-space attribution `(N, D) -> (N, D)` and generic one-hot sequence utilities (`explain_sequence`, `ism_sequence`, `dinuc_shuffle`). Downstream domain pipelines (e.g., genomic BigWig projection in `pydreg`) should construct `KernelModel` / `KernelExplainer` on their own side rather than adding domain dependencies here.

## Codebase Layout

- `src/kernelexplain/ir.py` — `KernelSpec` (7 kernel families: `linear`, `poly`, `sigmoid`, `rbf`, `laplacian`, `rational_quadratic`, `matern`), `KernelModel`, and `KernelEnsemble` (weighted additive ensembles).
- `src/kernelexplain/links.py` — `AffineTransform` (input scaling) and `OutputLink` (`identity`, `affine`, `expm1`, `exp`, `sigmoid`, coupled `ovr_sigmoid`, `custom`) with `apply()`, `derivative()`, `jacobian()`, and `rescale_multiplier()`.
- `src/kernelexplain/adapters.py` — `from_sklearn()`, `to_kernel_model()`. Unwraps `Pipeline` scalers, `TransformedTargetRegressor`, `CalibratedClassifierCV` (`ensemble=False` and `ensemble=True`), `BaggingRegressor`/`BaggingClassifier`, `VotingRegressor`/`VotingClassifier(voting="soft")`, `OneVsRestClassifier` (multiclass `ovr_sigmoid`, multilabel independent `sigmoid`, binary `[1 - p, p]`), OvO multi-class `SVC`, `cuML` SVR/SVC (`_gamma_val`, `CumlArray`/`cuDF`, `multiclass_svm`, `prob_svc`), multi-output `KernelRidge`, and `GaussianProcessRegressor` (additive `Sum` kernels, ARD, `ConstantKernel`, `WhiteKernel`, `normalize_y`).
- `src/kernelexplain/kernels.py` — Core attribution engine, `KernelExplainer` (persistent device-resident weights + `sv_chunk` + scoped `tf32`), and stateless `explain()`.
- `src/kernelexplain/sequence.py` — One-hot sequence `explain_sequence()`, single-pass 3-GEMM `ism_sequence()`, `uniform_sequence_baseline()`, and `dinuc_shuffle()`.
- `src/kernelexplain/backends/__init__.py` — Backend (`auto`/`cpu`/`cupy`) and dtype (`auto`/`float64`/`float32`) dispatch, `CUPY_CACHE_DIR` fallback.
- `src/kernelexplain/backends/numba.py` — Parallel Numba CPU kernels (RBF `erfcx` IG, RQ/Matérn substituted radial IG, `O(D log D)` knot-sweep Laplacian IG, zero-3D-tensor Laplacian DeepLIFT/gradient accumulation, product-kernel & arbitrary-degree polynomial Shapley, Altschul–Erickson `dinuc_shuffle`).
- `src/kernelexplain/backends/cupy.py` — Fused CuPy CUDA kernels (`float64` and mixed `float32`/`float64` variants) and `cupy_tf32_scope()`.
- `tests/` — Exactness and parity tests against numerical IG, brute-force `2^D` Shapley, brute-force ISM, `scikit-learn` estimators, and CPU vs. CuPy GPU parity.
- `benchmarks/` & `examples/` — Scaling/stiffness/Shapley benchmarks and executed notebooks.

## Commands

```bash
.venv/bin/pytest -q                # full test suite (runs CuPy GPU parity when CUDA is available)
.venv/bin/ruff check src tests     # linter (line-length = 100, target py310)
```

## Mathematical & Engineering Invariants

Preserve these invariants when modifying attribution code or adding kernels/backends:

1. **Output-link attribution semantics (`space`):**
   - `space="linear"` returns exact margin-space attributions before `output_link`.
   - `space="output"` with nonlinear or coupled `OutputLink`:
     - `method="ig"` **must** compute true output-space IG (`int_0^1 J(f(t)) @ grad f(t) dt`), not secant-rescaled margin IG. Use 1D scalar `u_i(t)` quadrature + a single `(B, n_sv) @ (n_sv, D)` GEMM per class (and knot-partitioned GL for Laplacian).
     - `method="deeplift"` applies the elementwise Rescale rule (and rejects coupled links like `ovr_sigmoid`).
     - `method="shapley"` **must** raise `ValueError` on nonlinear links in `space="output"` (exact polynomial-time Shapley is intractable through nonlinear outer links); callers must choose `space="linear"` or explicit `space="output_rescale"`.
2. **Radial IG stability & completeness:**
   - RBF IG uses overflow-free `erfcx` with a small-`gamma * a` Taylor/`phi_k` fallback and cancellation-free `b_mat`.
   - Matérn (`nu in {0.5, 1.5, 2.5}`) and Rational Quadratic IG must use analytic variable substitutions (`sinh` for Matérn, `tan` for RQ), enforce the FTC identity `w1 = (k_x - k_r) / a + t* w0`, and handle `kappa <= tol` analytically (`w0 = 0`) to avoid the Matérn `nu=0.5` `inf - inf` singularity on chords intersecting a support vector.
3. **Mixed `float32`/`float64` precision policy:**
   - `KernelModel` preserves `float32` `support_vectors` (half RAM/VRAM) while always keeping `dual_coef` and `intercept` in `float64` to avoid summation drift across large `n_sv`.
   - Mixed `float32`/`float64` compute applies on **CuPy GPU only** (`float32` GEMMs + native `erfcxf` with `double` fallback for `gamma * a < 1e-3`, `double` register/output accumulation). **Do not** add FP32 compute paths for CPU/Numba—CPUs gain no benefit from scalar FP32.
   - CuPy TF32 is `False` by default and must always be applied and restored via `cupy_tf32_scope()`.
4. **Memory & large-SV scaling:**
   - Never materialize 3D `(B, n_sv, D)` tensors (especially for Laplacian or Shapley).
   - Keep `sv_chunk` additive chunking working across all linear-margin paths and 2-pass nonlinear-link IG (default `16_384` on CuPy when `n_support > 32_768`).
   - Upload `support_vectors` and compute `sv_w2` in chunks inside `KernelExplainer` so peak VRAM does not spike with full-size temporary copies.
5. **Backend & Python compatibility:**
   - Target Python `>=3.10` (avoid 3.11+-only runtime imports like `typing.Self`).
   - Keep CPU Numba and CuPy CUDA kernels in strict numerical parity (`~1e-11` in `float64`, `~1e-4` in `float32` mixed precision), and test both small-batch (`B < 16`, SV-parallel) and large-batch (`B >= 16`, batch-parallel) CPU paths.

## Testing Expectations

When changing attribution math, adapters, or kernels:
- Verify **exactness** against an independent ground truth (high-order numerical IG on `km.predict`, `2^D` brute-force Shapley, or brute-force ISM), not just the completeness axiom.
- Include stiff/degenerate edge cases (`x == r`, tiny `delta`, chords passing through or near support vectors, tied Laplacian knots, zero-delta dummy features, ragged `sv_chunk` tails).
- Verify CPU vs. CuPy GPU parity (both `float64` and `dtype="float32"` where applicable) and run `.venv/bin/ruff check src tests`.
