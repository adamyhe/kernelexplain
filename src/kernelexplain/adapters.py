"""Adapters converting scikit-learn and cuML estimators into KernelModel IR."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np

from kernelexplain.ir import KernelEnsemble, KernelModel, KernelSpec
from kernelexplain.links import AffineTransform, OutputLink


def _unwrap_array(arr: Any) -> np.ndarray:
    """Convert NumPy, CuPy, CumlArray, cuDF/pandas, or SciPy sparse arrays to a NumPy array."""
    if hasattr(arr, "to_output") and callable(arr.to_output):
        arr = arr.to_output("numpy")
    elif hasattr(arr, "get") and callable(arr.get):
        arr = arr.get()
    elif hasattr(arr, "to_numpy") and callable(arr.to_numpy):
        arr = arr.to_numpy()
    elif hasattr(arr, "toarray") and callable(arr.toarray):
        arr = arr.toarray()
    return np.asarray(arr)


def _to_numpy_f64(arr: Any) -> np.ndarray:
    """Safely convert NumPy, SciPy sparse, or CuPy/cuML/cuDF arrays to contiguous float64."""
    return np.ascontiguousarray(_unwrap_array(arr), dtype=np.float64)


def _to_numpy_sv(arr: Any) -> np.ndarray:
    """Convert support vectors to contiguous float32 (if already float32) or float64."""
    np_arr = _unwrap_array(arr)
    dt = np.float32 if np_arr.dtype == np.float32 else np.float64
    return np.ascontiguousarray(np_arr, dtype=dt)


def _kernels_equal(a: KernelSpec, b: KernelSpec) -> bool:
    if (
        a.kind != b.kind
        or a.gamma != b.gamma
        or a.coef0 != b.coef0
        or a.degree != b.degree
        or a.length_scale != b.length_scale
        or a.alpha != b.alpha
        or a.nu != b.nu
        or a.scale != b.scale
    ):
        return False
    if a.feature_weights is None and b.feature_weights is None:
        return True
    if a.feature_weights is None or b.feature_weights is None:
        return False
    return bool(
        a.feature_weights.shape == b.feature_weights.shape
        and np.allclose(a.feature_weights, b.feature_weights, rtol=1e-12, atol=1e-12)
    )


def _affines_equal(a: AffineTransform | None, b: AffineTransform | None) -> bool:
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    return bool(
        a.shift.shape == b.shift.shape
        and np.allclose(a.shift, b.shift, rtol=1e-12, atol=1e-12)
        and np.allclose(a.scale, b.scale, rtol=1e-12, atol=1e-12)
    )


def _compose_affine(a: AffineTransform | None, b: AffineTransform) -> AffineTransform:
    """Compose ``b(a(x))``: ``((x - s1)/c1 - s2)/c2 = (x - (s1 + c1*s2)) / (c1*c2)``."""
    if a is None:
        return b
    return AffineTransform(shift=a.shift + a.scale * b.shift, scale=a.scale * b.scale)


def _extract_scaler(step: Any) -> AffineTransform:
    cls_name = type(step).__name__
    if cls_name == "StandardScaler":
        shift = (
            _to_numpy_f64(step.mean_)
            if getattr(step, "with_mean", True) and step.mean_ is not None
            else np.zeros(int(step.n_features_in_), dtype=np.float64)
        )
        scale = (
            _to_numpy_f64(step.scale_)
            if getattr(step, "with_std", True) and step.scale_ is not None
            else np.ones(int(step.n_features_in_), dtype=np.float64)
        )
        return AffineTransform(shift=shift, scale=scale)
    if cls_name == "MinMaxScaler":
        # z = x * scale_ + min_ = (x - (-min_/scale_)) / (1/scale_)
        s = _to_numpy_f64(step.scale_)
        m = _to_numpy_f64(step.min_)
        return AffineTransform(shift=-m / s, scale=1.0 / s)
    if cls_name == "RobustScaler":
        shift = (
            _to_numpy_f64(step.center_)
            if getattr(step, "with_centering", True) and step.center_ is not None
            else np.zeros(int(step.n_features_in_), dtype=np.float64)
        )
        scale = (
            _to_numpy_f64(step.scale_)
            if getattr(step, "with_scaling", True) and step.scale_ is not None
            else np.ones(int(step.n_features_in_), dtype=np.float64)
        )
        return AffineTransform(shift=shift, scale=scale)
    raise TypeError(
        f"Unsupported Pipeline preprocessing step {cls_name!r}. "
        "Supported scalers: StandardScaler, MinMaxScaler, RobustScaler."
    )


def _extract_gp_kernels(k: Any) -> tuple[list[KernelSpec], float]:
    """Unwrap an sklearn GaussianProcess kernel into ``(list[KernelSpec], constant_offset)``.

    Supports arbitrary additive ``Sum`` combinations of ``RBF``, ``Matern``,
    ``RationalQuadratic``, ``DotProduct``, ``ConstantKernel``, and ``WhiteKernel``,
    as well as ``ConstantKernel * k`` products.
    """
    cls_name = type(k).__name__

    if cls_name == "WhiteKernel":
        return [], 0.0

    if cls_name == "ConstantKernel":
        return [], float(k.constant_value)

    if cls_name == "Sum":
        specs1, bias1 = _extract_gp_kernels(k.k1)
        specs2, bias2 = _extract_gp_kernels(k.k2)
        return specs1 + specs2, bias1 + bias2

    if cls_name == "Product":
        k1, k2 = k.k1, k.k2
        n1, n2 = type(k1).__name__, type(k2).__name__
        if n1 == "ConstantKernel":
            specs, bias = _extract_gp_kernels(k2)
            c = float(k1.constant_value)
        elif n2 == "ConstantKernel":
            specs, bias = _extract_gp_kernels(k1)
            c = float(k2.constant_value)
        else:
            raise TypeError(f"Unsupported Product GP kernel: {k!r}")
        scaled = [
            KernelSpec(
                kind=spec.kind,
                gamma=spec.gamma,
                coef0=spec.coef0,
                degree=spec.degree,
                length_scale=spec.length_scale,
                alpha=spec.alpha,
                nu=spec.nu,
                scale=spec.scale * c,
                feature_weights=spec.feature_weights,
            )
            for spec in specs
        ]
        return scaled, bias * c

    if cls_name == "RBF":
        ls = np.asarray(k.length_scale, dtype=np.float64)
        if ls.ndim == 0 or ls.size == 1:
            l_val = float(ls.ravel()[0])
            return [KernelSpec(kind="rbf", gamma=0.5 / (l_val * l_val))], 0.0
        # Anisotropic ARD RBF: exp(-0.5 * sum_j ((x_j - s_j) / ls_j)^2)
        return [KernelSpec(kind="rbf", gamma=0.5, feature_weights=1.0 / (ls * ls))], 0.0

    if cls_name == "Matern":
        ls = np.asarray(k.length_scale, dtype=np.float64)
        nu = float(k.nu)
        if ls.ndim == 0 or ls.size == 1:
            return [KernelSpec(kind="matern", length_scale=float(ls.ravel()[0]), nu=nu)], 0.0
        return [
            KernelSpec(kind="matern", length_scale=1.0, nu=nu, feature_weights=1.0 / (ls * ls))
        ], 0.0

    if cls_name == "RationalQuadratic":
        return [
            KernelSpec(
                kind="rational_quadratic",
                length_scale=float(k.length_scale),
                alpha=float(k.alpha),
            )
        ], 0.0

    if cls_name == "DotProduct":
        # DotProduct(sigma_0): sigma_0^2 + x . s
        return [KernelSpec(kind="linear", scale=1.0)], float(k.sigma_0) ** 2

    raise TypeError(f"Unsupported GaussianProcess kernel: {k!r}")


def _extract_svm_kernel_spec(est: Any) -> KernelSpec:
    kind = str(est.kernel)
    gamma_raw = getattr(est, "_gamma", None)
    if gamma_raw is None:
        gamma_raw = getattr(est, "_gamma_val", None)
    if gamma_raw is None:
        gamma_raw = getattr(est, "gamma", 1.0)
    try:
        gamma = float(gamma_raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Could not resolve numeric gamma from estimator (gamma={gamma_raw!r}). "
            "Ensure the estimator is fitted or construct a KernelModel directly."
        ) from exc
    coef0 = float(getattr(est, "coef0", 0.0))
    degree = int(getattr(est, "degree", 3))
    if kind == "linear":
        return KernelSpec(kind="linear")
    if kind == "rbf":
        return KernelSpec(kind="rbf", gamma=gamma)
    if kind == "poly":
        return KernelSpec(kind="poly", gamma=gamma, coef0=coef0, degree=degree)
    if kind == "sigmoid":
        return KernelSpec(kind="sigmoid", gamma=gamma, coef0=coef0)
    raise ValueError(f"Unsupported SVM kernel: {kind!r}")


def from_sklearn(
    estimator: Any,
    *,
    output: Literal["auto", "margin", "probability"] = "auto",
) -> KernelModel | KernelEnsemble:
    """Convert a fitted scikit-learn (or cuML) kernel model, Pipeline, or ensemble into IR.

    Supported estimators:
    - ``Pipeline`` containing ``StandardScaler`` / ``MinMaxScaler`` / ``RobustScaler`` + kernel model/ensemble
    - ``TransformedTargetRegressor`` wrapping any supported regressor
    - ``CalibratedClassifierCV(..., method="sigmoid")`` (both ``ensemble=False`` and ``ensemble=True``)
    - ``BaggingRegressor``, ``BaggingClassifier``, ``VotingRegressor``, ``VotingClassifier(voting="soft")``
    - ``SVR``, ``NuSVR``, ``SVC``, ``NuSVC`` (binary & OvO / ``OneVsRestClassifier``, sklearn & cuML)
    - ``KernelRidge`` (single-output & multi-output; ``linear``, ``rbf``, ``poly``, ``sigmoid``, ``laplacian``)
    - ``GaussianProcessRegressor`` (``RBF``, ``Matern``, ``RationalQuadratic``, ``DotProduct``,
      including additive ``Sum`` kernels, ARD length scales, ``ConstantKernel``, ``WhiteKernel``,
      and ``normalize_y=True``)
    """
    cls_name = type(estimator).__name__

    # Unwrap Pipeline
    if cls_name == "Pipeline":
        affine: AffineTransform | None = None
        steps = list(estimator.steps)
        for _, step in steps[:-1]:
            if step is None or step == "passthrough":
                continue
            affine = _compose_affine(affine, _extract_scaler(step))
        km = from_sklearn(steps[-1][1], output=output)
        feat_names = getattr(estimator, "feature_names_in_", None)
        fnames_tuple = tuple(str(c) for c in feat_names) if feat_names is not None else None
        if isinstance(km, KernelEnsemble):
            if affine is not None:
                for m in km.models:
                    m.input_transform = (
                        _compose_affine(affine, m.input_transform) if m.input_transform else affine
                    )
            if fnames_tuple is not None and km.feature_names is None:
                km.feature_names = fnames_tuple
            return km
        if affine is not None:
            km.input_transform = (
                _compose_affine(affine, km.input_transform) if km.input_transform else affine
            )
        if fnames_tuple is not None and km.feature_names is None:
            km.feature_names = fnames_tuple
        return km

    # Unwrap CalibratedClassifierCV(..., method="sigmoid", ensemble=False | True)
    if cls_name == "CalibratedClassifierCV":
        cal_list = getattr(estimator, "calibrated_classifiers_", None)
        if not cal_list:
            raise ValueError("CalibratedClassifierCV is not fitted (no calibrated_classifiers_).")
        members: list[KernelModel] = []
        for cc in cal_list:
            inner = from_sklearn(cc.estimator, output="margin")
            if isinstance(inner, KernelEnsemble):
                raise TypeError(
                    "CalibratedClassifierCV wrapping an ensemble estimator is not supported."
                )
            if output in ("auto", "probability"):
                cals = getattr(cc, "calibrators", [])
                if len(cals) != 1 or not (hasattr(cals[0], "a_") and hasattr(cals[0], "b_")):
                    raise ValueError(
                        "CalibratedClassifierCV only supports binary sigmoid (Platt) calibration."
                    )
                inner.output_link = OutputLink(
                    kind="sigmoid",
                    platt_a=-float(cals[0].a_),
                    platt_b=-float(cals[0].b_),
                )
            members.append(inner)
        if len(members) == 1:
            return members[0]
        feat_names_raw = getattr(estimator, "feature_names_in_", None)
        fnames = tuple(str(c) for c in feat_names_raw) if feat_names_raw is not None else None
        return KernelEnsemble(
            models=tuple(members),
            weights=np.full(len(members), 1.0 / len(members), dtype=np.float64),
            feature_names=fnames,
            squeeze_output=members[0].squeeze_output,
        )

    # Unwrap BaggingRegressor / BaggingClassifier
    if cls_name in ("BaggingRegressor", "BaggingClassifier"):
        ests = getattr(estimator, "estimators_", None)
        if not ests:
            raise ValueError(f"{cls_name} is not fitted (no estimators_).")
        n_feat_in = int(getattr(estimator, "n_features_in_", 0))
        est_feats = getattr(estimator, "estimators_features_", None)
        if est_feats is not None and n_feat_in > 0:
            expected_idx = np.arange(n_feat_in)
            for f_idx in est_feats:
                if not np.array_equal(np.asarray(f_idx), expected_idx):
                    raise ValueError(
                        f"{cls_name} with feature subsampling (max_features < 1.0) is not supported."
                    )
        sub_out: Literal["auto", "margin", "probability"] = (
            "probability" if cls_name == "BaggingClassifier" and output == "auto" else output
        )
        sub_models = [from_sklearn(sub, output=sub_out) for sub in ests]
        feat_names_raw = getattr(estimator, "feature_names_in_", None)
        fnames = tuple(str(c) for c in feat_names_raw) if feat_names_raw is not None else None
        return KernelEnsemble(
            models=tuple(sub_models),  # type: ignore[arg-type]
            weights=np.full(len(sub_models), 1.0 / len(sub_models), dtype=np.float64),
            feature_names=fnames,
            squeeze_output=sub_models[0].squeeze_output,
        )

    # Unwrap VotingRegressor / VotingClassifier(voting="soft")
    if cls_name in ("VotingRegressor", "VotingClassifier"):
        if cls_name == "VotingClassifier" and getattr(estimator, "voting", "hard") != "soft":
            raise ValueError(
                "VotingClassifier requires voting='soft' (hard majority voting is non-differentiable)."
            )
        ests = getattr(estimator, "estimators_", None)
        if not ests:
            raise ValueError(f"{cls_name} is not fitted (no estimators_).")
        sub_out_v: Literal["auto", "margin", "probability"] = (
            "probability" if cls_name == "VotingClassifier" and output == "auto" else output
        )
        sub_models = [from_sklearn(sub, output=sub_out_v) for sub in ests]
        raw_weights = getattr(estimator, "weights", None)
        if raw_weights is None:
            w = np.full(len(sub_models), 1.0 / len(sub_models), dtype=np.float64)
        else:
            w = np.asarray(raw_weights, dtype=np.float64).ravel()
            w = w / float(np.sum(w))
        feat_names_raw = getattr(estimator, "feature_names_in_", None)
        fnames = tuple(str(c) for c in feat_names_raw) if feat_names_raw is not None else None
        return KernelEnsemble(
            models=tuple(sub_models),  # type: ignore[arg-type]
            weights=w,
            feature_names=fnames,
            squeeze_output=sub_models[0].squeeze_output,
        )

    # Unwrap TransformedTargetRegressor
    if cls_name == "TransformedTargetRegressor":
        inner = from_sklearn(estimator.regressor_, output=output)
        inv = getattr(estimator, "inverse_func", None)
        func = getattr(estimator, "func", None)
        transformer = getattr(estimator, "transformer_", None)
        if func is np.log1p or inv is np.expm1:
            link = OutputLink(kind="expm1")
        elif func is np.log or inv is np.exp:
            link = OutputLink(kind="exp")
        elif inv is not None:
            link = OutputLink(kind="custom", func=inv)
        elif transformer is not None and type(transformer).__name__ == "StandardScaler":
            y_scale = (
                _to_numpy_f64(transformer.scale_).ravel()
                if transformer.scale_ is not None
                else 1.0
            )
            y_center = (
                _to_numpy_f64(transformer.mean_).ravel()
                if transformer.mean_ is not None
                else 0.0
            )
            link = OutputLink(kind="affine", y_scale=y_scale, y_center=y_center)
        elif transformer is not None and hasattr(transformer, "inverse_transform"):
            def _inv_fn(z: np.ndarray, _t=transformer) -> np.ndarray:
                orig_shape = z.shape
                out = _t.inverse_transform(z.reshape(-1, 1))
                return np.asarray(out, dtype=np.float64).reshape(orig_shape)

            link = OutputLink(kind="custom", func=_inv_fn)
        else:
            return inner

        if isinstance(inner, KernelEnsemble):
            if not link.is_affine:
                raise ValueError(
                    f"TransformedTargetRegressor with nonlinear link {link.kind!r} wrapping an "
                    "ensemble regressor is not supported."
                )
            ys = np.broadcast_to(
                np.asarray(link.y_scale, dtype=np.float64), (inner.n_outputs,)
            ).copy()
            yc = np.broadcast_to(
                np.asarray(link.y_center, dtype=np.float64), (inner.n_outputs,)
            ).copy()
            for m in inner.models:
                if not m.output_link.is_affine:
                    raise ValueError(
                        "Cannot compose affine target transform onto ensemble member with "
                        f"nonlinear link {m.output_link.kind!r}."
                    )
                old_s = np.broadcast_to(
                    np.asarray(m.output_link.y_scale, dtype=np.float64), (m.n_outputs,)
                )
                old_c = np.broadcast_to(
                    np.asarray(m.output_link.y_center, dtype=np.float64), (m.n_outputs,)
                )
                m.output_link = OutputLink(
                    kind="affine",
                    y_scale=old_s * ys,
                    y_center=old_c * ys,
                )
            inner.intercept = inner.intercept * ys + yc
            return inner

        inner.output_link = link
        return inner

    # Unwrap OneVsRestClassifier wrapping binary kernel classifiers (e.g. SVC, CalibratedClassifierCV)
    if cls_name == "OneVsRestClassifier":
        sub_models = [from_sklearn(sub, output=output) for sub in estimator.estimators_]
        if not sub_models:
            raise ValueError("OneVsRestClassifier has no fitted estimators.")
        first = sub_models[0]
        for m in sub_models[1:]:
            if not _kernels_equal(m.kernel, first.kernel):
                raise ValueError("All OneVsRestClassifier estimators must share the same kernel.")
            if not _affines_equal(m.input_transform, first.input_transform):
                raise ValueError(
                    "All OneVsRestClassifier estimators must share the same input_transform."
                )

        classes = getattr(estimator, "classes_", None)
        out_names = tuple(str(c) for c in classes) if classes is not None else None
        multilabel = bool(getattr(estimator, "multilabel_", False))

        # Binary OneVsRestClassifier has a single fitted estimator:
        # - decision_function returns 1D margin for positive class
        # - predict_proba returns 2 columns [1 - p, p]
        if len(sub_models) == 1:
            if first.output_link.kind == "sigmoid":
                a0 = float(first.output_link.platt_a)
                b0 = float(first.output_link.platt_b)
                return KernelModel(
                    support_vectors=first.support_vectors,
                    dual_coef=np.vstack([first.dual_coef[0], first.dual_coef[0]]),
                    intercept=np.array([first.intercept[0], first.intercept[0]], dtype=np.float64),
                    kernel=first.kernel,
                    input_transform=first.input_transform,
                    output_link=OutputLink(
                        kind="sigmoid",
                        platt_a=np.array([-a0, a0], dtype=np.float64),
                        platt_b=np.array([-b0, b0], dtype=np.float64),
                    ),
                    feature_names=first.feature_names,
                    output_names=out_names,
                    squeeze_output=False,
                )
            return KernelModel(
                support_vectors=first.support_vectors,
                dual_coef=first.dual_coef,
                intercept=first.intercept,
                kernel=first.kernel,
                input_transform=first.input_transform,
                output_link=first.output_link,
                feature_names=first.feature_names,
                output_names=out_names,
                squeeze_output=True,
            )

        # Multiclass / multilabel: stack SVs into block-diagonal dual_coef
        total_sv = sum(m.n_support for m in sub_models)
        n_classes = len(sub_models)
        sv_all = np.vstack([m.support_vectors for m in sub_models])
        dual_all = np.zeros((n_classes, total_sv), dtype=np.float64)
        intercept_all = np.zeros((n_classes,), dtype=np.float64)
        offset = 0
        for c_idx, m in enumerate(sub_models):
            dual_all[c_idx, offset : offset + m.n_support] = m.dual_coef[0]
            intercept_all[c_idx] = m.intercept[0]
            offset += m.n_support

        link_kinds = {m.output_link.kind for m in sub_models}
        if link_kinds == {"identity"}:
            out_link = OutputLink(kind="identity")
        elif link_kinds == {"sigmoid"}:
            a_vec = np.array([float(m.output_link.platt_a) for m in sub_models], dtype=np.float64)
            b_vec = np.array([float(m.output_link.platt_b) for m in sub_models], dtype=np.float64)
            out_link = OutputLink(
                kind="sigmoid" if multilabel else "ovr_sigmoid",
                platt_a=a_vec,
                platt_b=b_vec,
            )
        else:
            raise ValueError(
                f"Unsupported or mismatched output links across OneVsRestClassifier estimators: "
                f"{sorted(link_kinds)}."
            )

        return KernelModel(
            support_vectors=sv_all,
            dual_coef=dual_all,
            intercept=intercept_all,
            kernel=first.kernel,
            input_transform=first.input_transform,
            output_link=out_link,
            feature_names=first.feature_names,
            output_names=out_names,
            squeeze_output=False,
        )

    feat_names_raw = getattr(estimator, "feature_names_in_", None)
    feature_names = tuple(str(c) for c in feat_names_raw) if feat_names_raw is not None else None

    # SVR / NuSVR (sklearn or cuML)
    if cls_name in ("SVR", "NuSVR"):
        sv = _to_numpy_sv(estimator.support_vectors_)
        dc = _to_numpy_f64(estimator.dual_coef_).reshape(1, -1)
        b = _to_numpy_f64(estimator.intercept_).ravel()
        return KernelModel(
            support_vectors=sv,
            dual_coef=dc,
            intercept=b,
            kernel=_extract_svm_kernel_spec(estimator),
            feature_names=feature_names,
            squeeze_output=True,
        )

    # SVC / NuSVC (sklearn or cuML)
    if cls_name in ("SVC", "NuSVC"):
        # cuML SVC(probability=True) delegates calibration to an internal CalibratedClassifierCV
        if (
            output == "probability"
            and getattr(estimator, "prob_svc", None) is not None
            and not hasattr(estimator, "probA_")
        ):
            return from_sklearn(estimator.prob_svc, output=output)

        classes_raw = getattr(estimator, "classes_", None)
        classes = _unwrap_array(classes_raw).ravel() if classes_raw is not None else None
        n_classes = len(classes) if classes is not None else 2

        # cuML multiclass SVC delegates to an internal multiclass_svm wrapper
        mc_svm = getattr(estimator, "multiclass_svm", None)
        if n_classes > 2 and mc_svm is not None:
            mc_inner = getattr(mc_svm, "multiclass_estimator", mc_svm)
            if type(mc_inner).__name__ == "OneVsRestClassifier":
                return from_sklearn(mc_inner, output=output)
            sub_ests = getattr(mc_inner, "estimators_", None)
            if sub_ests:
                if output == "probability":
                    raise ValueError(
                        "Multi-class probability attribution on cuML SVC is not supported via "
                        "native multiclass_svm; use output='margin' or OneVsRestClassifier."
                    )
                sub_models = [from_sklearn(sub, output="margin") for sub in sub_ests]
                first = sub_models[0]
                for m in sub_models[1:]:
                    if not _kernels_equal(m.kernel, first.kernel):
                        raise ValueError(
                            "All multiclass SVC sub-estimators must share the same kernel."
                        )
                total_sv = sum(m.n_support for m in sub_models)
                n_out = len(sub_models)
                sv_all = np.vstack([m.support_vectors for m in sub_models])
                dual_all = np.zeros((n_out, total_sv), dtype=np.float64)
                intercept_all = np.zeros((n_out,), dtype=np.float64)
                offset = 0
                for idx, m in enumerate(sub_models):
                    dual_all[idx, offset : offset + m.n_support] = m.dual_coef[0]
                    intercept_all[idx] = m.intercept[0]
                    offset += m.n_support
                if n_out == n_classes:
                    out_names = (
                        tuple(str(c) for c in classes) if classes is not None else None
                    )
                else:
                    out_names = tuple(
                        f"{classes[i] if classes is not None else i}_vs_"
                        f"{classes[j] if classes is not None else j}"
                        for i in range(n_classes)
                        for j in range(i + 1, n_classes)
                    )
                return KernelModel(
                    support_vectors=sv_all,
                    dual_coef=dual_all,
                    intercept=intercept_all,
                    kernel=first.kernel,
                    input_transform=first.input_transform,
                    feature_names=feature_names,
                    output_names=out_names,
                    squeeze_output=False,
                )

        sv = _to_numpy_sv(estimator.support_vectors_)
        b = _to_numpy_f64(estimator.intercept_).ravel()
        kernel = _extract_svm_kernel_spec(estimator)

        if n_classes == 2:
            dc = _to_numpy_f64(estimator.dual_coef_).reshape(1, -1)
            link = OutputLink(kind="identity")
            if output == "probability":
                if not getattr(estimator, "probability", False):
                    raise ValueError(
                        "output='probability' requires SVC/NuSVC fitted with probability=True."
                    )
                if not (hasattr(estimator, "probA_") and hasattr(estimator, "probB_")):
                    raise ValueError(
                        "Estimator does not expose Platt scaling parameters (probA_, probB_). "
                        "Use CalibratedClassifierCV(..., method='sigmoid', ensemble=False) or "
                        "output='margin'."
                    )
                # LIBSVM / sklearn Platt scaling: P(y=1|f) = 1 / (1 + exp(probA * f - probB))
                prob_a = float(_to_numpy_f64(estimator.probA_).ravel()[0])
                prob_b = float(_to_numpy_f64(estimator.probB_).ravel()[0])
                link = OutputLink(kind="sigmoid", platt_a=-prob_a, platt_b=prob_b)
            return KernelModel(
                support_vectors=sv,
                dual_coef=dc,
                intercept=b,
                kernel=kernel,
                output_link=link,
                feature_names=feature_names,
                squeeze_output=True,
            )

        # Multi-class OvO SVC: expand pairwise classifiers (i < j) matching decision_function_shape='ovo'
        if output == "probability":
            raise ValueError(
                "Multi-class probability attribution is supported via OneVsRestClassifier(SVC(probability=True)); "
                "for native multi-class OvO SVC, use output='margin'."
            )
        n_sv_per_cls = np.asarray(_unwrap_array(estimator.n_support_), dtype=np.int64)
        starts = np.concatenate([[0], np.cumsum(n_sv_per_cls)])
        dc_raw = _to_numpy_f64(estimator.dual_coef_)  # shape (n_classes - 1, n_sv)
        n_pairs = n_classes * (n_classes - 1) // 2
        dc_ovo = np.zeros((n_pairs, sv.shape[0]), dtype=np.float64)
        pair_names: list[str] = []
        p_idx = 0
        for i in range(n_classes):
            for j in range(i + 1, n_classes):
                s_i, e_i = int(starts[i]), int(starts[i + 1])
                s_j, e_j = int(starts[j]), int(starts[j + 1])
                # In LIBSVM, dual_coef_[j - 1, s_i:e_i] holds coefs for class i vs j,
                # and dual_coef_[i, s_j:e_j] holds coefs for class j vs i.
                dc_ovo[p_idx, s_i:e_i] = dc_raw[j - 1, s_i:e_i]
                dc_ovo[p_idx, s_j:e_j] = dc_raw[i, s_j:e_j]
                c_i = classes[i] if classes is not None else i
                c_j = classes[j] if classes is not None else j
                pair_names.append(f"{c_i}_vs_{c_j}")
                p_idx += 1
        return KernelModel(
            support_vectors=sv,
            dual_coef=dc_ovo,
            intercept=b,
            kernel=kernel,
            feature_names=feature_names,
            output_names=tuple(pair_names),
            squeeze_output=False,
        )

    # KernelRidge
    if cls_name == "KernelRidge":
        sv = _to_numpy_sv(estimator.X_fit_)
        dc_raw = _to_numpy_f64(estimator.dual_coef_)
        squeeze = dc_raw.ndim == 1
        dc = dc_raw[None, :] if squeeze else dc_raw.T
        kind = str(estimator.kernel)
        gamma = float(estimator.gamma) if estimator.gamma is not None else 1.0 / sv.shape[1]
        coef0 = float(getattr(estimator, "coef0", 1.0))
        degree = int(getattr(estimator, "degree", 3))
        if kind == "linear":
            kspec = KernelSpec(kind="linear")
        elif kind == "rbf":
            kspec = KernelSpec(kind="rbf", gamma=gamma)
        elif kind == "laplacian":
            kspec = KernelSpec(kind="laplacian", gamma=gamma)
        elif kind == "poly" or kind == "polynomial":
            kspec = KernelSpec(kind="poly", gamma=gamma, coef0=coef0, degree=degree)
        elif kind == "sigmoid":
            kspec = KernelSpec(kind="sigmoid", gamma=gamma, coef0=coef0)
        else:
            raise ValueError(f"Unsupported KernelRidge kernel: {kind!r}")
        return KernelModel(
            support_vectors=sv,
            dual_coef=dc,
            intercept=np.zeros(dc.shape[0], dtype=np.float64),
            kernel=kspec,
            feature_names=feature_names,
            squeeze_output=squeeze,
        )

    # GaussianProcessRegressor
    if cls_name == "GaussianProcessRegressor":
        sv = _to_numpy_sv(estimator.X_train_)
        alpha_raw = _to_numpy_f64(estimator.alpha_)
        squeeze = alpha_raw.ndim == 1 or alpha_raw.shape[1] == 1
        dc = alpha_raw.reshape(1, -1) if squeeze else alpha_raw.T
        kspecs, const_bias = _extract_gp_kernels(estimator.kernel_)
        # Account for additive ConstantKernel (const_bias * sum(alpha)) and normalize_y
        intercept = const_bias * np.sum(dc, axis=1)
        y_mean = _to_numpy_f64(getattr(estimator, "_y_train_mean", np.zeros(dc.shape[0]))).ravel()
        y_std = _to_numpy_f64(getattr(estimator, "_y_train_std", np.ones(dc.shape[0]))).ravel()
        if y_mean.shape[0] == 1 and dc.shape[0] > 1:
            y_mean = np.repeat(y_mean, dc.shape[0])
        if y_std.shape[0] == 1 and dc.shape[0] > 1:
            y_std = np.repeat(y_std, dc.shape[0])
        # Fold y_std and y_mean directly into dual_coef and intercept (exact for any multi-output GP!)
        dc = dc * y_std[:, None]
        intercept = intercept * y_std + y_mean
        if not kspecs:
            raise ValueError(f"GaussianProcessRegressor kernel has no non-constant terms: {estimator.kernel_!r}")
        if len(kspecs) == 1:
            return KernelModel(
                support_vectors=sv,
                dual_coef=dc,
                intercept=intercept,
                kernel=kspecs[0],
                feature_names=feature_names,
                squeeze_output=squeeze,
            )
        zero_b = np.zeros(dc.shape[0], dtype=np.float64)
        gp_members = tuple(
            KernelModel(
                support_vectors=sv,
                dual_coef=dc,
                intercept=zero_b,
                kernel=ks,
                feature_names=feature_names,
                squeeze_output=squeeze,
            )
            for ks in kspecs
        )
        return KernelEnsemble(
            models=gp_members,
            weights=np.ones(len(gp_members), dtype=np.float64),
            intercept=intercept,
            feature_names=feature_names,
            squeeze_output=squeeze,
        )

    raise TypeError(f"Unsupported estimator type for from_sklearn(): {cls_name!r}")


def to_kernel_model(
    model: Any,
    *,
    output: Literal["auto", "margin", "probability"] = "auto",
) -> KernelModel | KernelEnsemble:
    """Coerce a :class:`KernelModel`, :class:`KernelEnsemble`, or sklearn/cuML estimator into IR."""
    if isinstance(model, (KernelModel, KernelEnsemble)):
        return model
    return from_sklearn(model, output=output)
