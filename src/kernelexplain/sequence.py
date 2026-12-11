"""Exact single-pass sequence attribution (DeepLIFT / hypothetical) and ISM for any alphabet.

Vectorized into batched BLAS GEMMs across sequences/references with seamless NumPy (CPU)
and CuPy (CUDA GPU) dispatch.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

import numpy as np

from kernelexplain.adapters import to_kernel_model
from kernelexplain.backend import (
    BackendName,
    get_xp_and_erfcx,
    numba_available,
    resolve_backend,
    to_host,
)
from kernelexplain.ir import KernelModel
from kernelexplain.kernels import (
    AttrSpace,
    _kernel_g_and_deriv,
    _kernel_g_and_deriv_xp,
    _secant_multiplier_xp,
)

SequenceMode = Literal["importance", "hypothetical"]


def encode_sequence(
    sequences: str | Sequence[str] | np.ndarray,
    *,
    alphabet: str = "ACGT",
) -> np.ndarray:
    """Encode strings or integer codes into ``uint8[N, L]`` indices in ``0 .. len(alphabet)-1``."""
    alpha_size = len(alphabet)
    if isinstance(sequences, np.ndarray):
        codes = np.asarray(sequences, dtype=np.uint8)
        if codes.ndim == 1:
            codes = codes[None, :]
        if codes.ndim != 2 or np.any(codes >= alpha_size):
            raise ValueError(f"Invalid code array of shape {codes.shape} for alphabet {alphabet!r}.")
        return np.ascontiguousarray(codes)

    seq_list = [sequences] if isinstance(sequences, str) else list(sequences)
    if not seq_list:
        return np.empty((0, 0), dtype=np.uint8)
    length = len(seq_list[0])
    lut = np.full(256, 255, dtype=np.uint8)
    for idx, ch in enumerate(alphabet):
        lut[ord(ch.upper())] = idx
        lut[ord(ch.lower())] = idx

    out = np.empty((len(seq_list), length), dtype=np.uint8)
    for i, s in enumerate(seq_list):
        if len(s) != length:
            raise ValueError(f"Sequence {i} has length {len(s)}, expected {length}.")
        raw = np.frombuffer(s.encode("ascii"), dtype=np.uint8)
        row = lut[raw]
        if np.any(row >= alpha_size):
            raise ValueError(f"Sequence {i} ({s!r}) contains symbol outside alphabet {alphabet!r}.")
        out[i] = row
    return out


def onehot_encode_sequence(
    sequences: str | Sequence[str] | np.ndarray,
    *,
    alphabet: str = "ACGT",
    dtype: np.dtype | type = np.float64,
) -> np.ndarray:
    """Encode sequences into position-major one-hot matrix ``[N, L * len(alphabet)]``."""
    codes = encode_sequence(sequences, alphabet=alphabet)
    n, length = codes.shape
    a_size = len(alphabet)
    out = np.zeros((n, length * a_size), dtype=dtype)
    rows = np.arange(n)
    codes_i = codes.astype(np.intp)
    for p in range(length):
        out[rows, p * a_size + codes_i[:, p]] = 1.0
    return out


def _validate_sv_onehot(km: KernelModel, alphabet_size: int) -> int:
    """Validate that support vectors are position-major 0/1 one-hot and return ``seq_len``."""
    if km.n_features % alphabet_size != 0:
        raise ValueError(
            f"Model n_features={km.n_features} is not divisible by alphabet_size={alphabet_size}."
        )
    seq_len = km.n_features // alphabet_size
    sv_3d = km.support_vectors.reshape(km.n_support, seq_len, alphabet_size)
    row_sums = np.sum(sv_3d, axis=2)
    max_vals = np.max(sv_3d, axis=2)
    if not (np.allclose(row_sums, 1.0, atol=1e-6) and np.allclose(max_vals, 1.0, atol=1e-6)):
        raise ValueError(
            "sequence attribution/ISM requires position-major one-hot support vectors (shape [n_sv, L*A])."
        )
    return seq_len


def _dinuc_shuffle_single(
    seq: np.ndarray, alphabet_size: int, n_shuffles: int, rng: np.random.Generator
) -> np.ndarray:
    """Exact Altschul–Erickson dinucleotide shuffle for any discrete alphabet."""
    seq_len = int(seq.shape[0])
    out = np.empty((n_shuffles, seq_len), dtype=np.uint8)
    if seq_len <= 2:
        out[:] = seq
        return out

    edges: list[list[int]] = [[] for _ in range(alphabet_size)]
    for t in range(seq_len - 1):
        edges[int(seq[t])].append(int(seq[t + 1]))

    start = int(seq[0])
    root = int(seq[seq_len - 1])
    active = [u for u in range(alphabet_size) if u != root and len(edges[u]) > 0]

    for s in range(n_shuffles):
        last_v = [0] * alphabet_size
        if active:
            max_hops = len(active) + 1
            while True:
                for u in active:
                    lst = edges[u]
                    last_v[u] = lst[int(rng.integers(len(lst)))]
                ok = True
                for u in active:
                    cur = u
                    for _ in range(max_hops):
                        if cur == root:
                            break
                        cur = last_v[cur]
                    else:
                        ok = False
                        break
                if ok:
                    break

        adj: list[list[int]] = []
        for u in range(alphabet_size):
            lst = list(edges[u])
            if u in active:
                lst.remove(last_v[u])
                if len(lst) > 1:
                    rng.shuffle(lst)
                lst.append(last_v[u])
            elif len(lst) > 1:
                rng.shuffle(lst)
            adj.append(lst)

        pos = [0] * alphabet_size
        cur = start
        out[s, 0] = cur
        for t in range(1, seq_len):
            nxt = adj[cur][pos[cur]]
            pos[cur] += 1
            out[s, t] = nxt
            cur = nxt
    return out


def dinuc_shuffle(
    sequences: str | Sequence[str] | np.ndarray,
    *,
    alphabet: str = "ACGT",
    n_shuffles: int = 10,
    random_state: int = 42,
) -> list[str] | list[list[str]] | np.ndarray:
    """Exact Altschul–Erickson dinucleotide shuffle preserving dinucleotide counts and ends."""
    if n_shuffles < 1:
        raise ValueError(f"n_shuffles must be >= 1, got {n_shuffles}.")
    rng = np.random.default_rng(random_state)
    a_size = len(alphabet)
    codes = encode_sequence(sequences, alphabet=alphabet)
    n_q, seq_len = codes.shape
    if numba_available() and n_q > 0:
        from kernelexplain.numba_backend import dinuc_shuffle_numba

        seeds = rng.integers(1, (1 << 63) - 1, size=n_q, dtype=np.int64)
        shuf = dinuc_shuffle_numba(codes, a_size, n_shuffles, seeds)
    else:
        shuf = np.empty((n_q, n_shuffles, seq_len), dtype=np.uint8)
        for i in range(n_q):
            shuf[i] = _dinuc_shuffle_single(codes[i], a_size, n_shuffles, rng)

    if isinstance(sequences, np.ndarray):
        return shuf
    chars = np.array(list(alphabet), dtype="U1")
    if isinstance(sequences, str):
        return ["".join(chars[shuf[0, k]]) for k in range(n_shuffles)]
    return [["".join(chars[shuf[i, k]]) for k in range(n_shuffles)] for i in range(n_q)]


def uniform_sequence_baseline(
    model: Any,
    *,
    alphabet: str = "ACGT",
    space: AttrSpace = "output",
    output: Literal["auto", "margin", "probability"] = "auto",
) -> float | np.ndarray:
    """Exact analytical baseline score under a uniform distribution over ``alphabet``."""
    km = to_kernel_model(model, output=output)
    a_size = len(alphabet)
    if km.n_features % a_size != 0:
        raise ValueError(f"n_features={km.n_features} not divisible by len(alphabet)={a_size}.")
    if km.kernel.feature_weights is not None or km.input_transform is not None:
        raise ValueError(
            "uniform_sequence_baseline requires unweighted one-hot sequences without input scaling."
        )
    seq_len = km.n_features // a_size
    if km.kernel.kind in ("linear", "poly", "sigmoid"):
        u0 = np.full(km.n_support, float(seq_len) / float(a_size), dtype=np.float64)
    else:
        u0 = np.full(
            km.n_support, 2.0 * float(seq_len) * float(a_size - 1) / float(a_size), dtype=np.float64
        )
    k0, _ = _kernel_g_and_deriv(km.kernel, u0)
    f_lin = km.dual_coef @ k0 + km.intercept
    val = km.output_link.apply(f_lin) if space == "output" else f_lin
    if km.squeeze_output and km.n_outputs == 1:
        return float(val[0])
    return val


def ism_sequence(
    model: Any,
    sequences: str | Sequence[str] | np.ndarray,
    *,
    alphabet: str = "ACGT",
    space: AttrSpace = "output",
    output: Literal["auto", "margin", "probability"] = "auto",
    backend: BackendName = "auto",
    batch_size: int = 512,
) -> np.ndarray:
    """Exact single-pass *in silico* mutagenesis ``[N, A, L]`` for any one-hot kernel machine.

    Uses batched BLAS GEMMs across sequences (NumPy CPU or CuPy CUDA GPU) for all 7
    kernel types (RBF, Laplacian, Linear, Polynomial, Sigmoid, Rational Quadratic, Matérn).
    """
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}.")
    km = to_kernel_model(model, output=output)
    if km.kernel.feature_weights is not None or km.input_transform is not None:
        raise ValueError("ism_sequence requires unweighted one-hot sequences without input scaling.")
    a_size = len(alphabet)
    seq_len = _validate_sv_onehot(km, a_size)
    q_codes = encode_sequence(sequences, alphabet=alphabet)
    was_single = isinstance(sequences, str) or (
        isinstance(sequences, np.ndarray) and sequences.ndim == 1
    )
    n_q = q_codes.shape[0]
    if q_codes.shape[1] != seq_len:
        raise ValueError(f"Sequence length {q_codes.shape[1]} != model seq_len {seq_len}.")

    resolved = resolve_backend(backend, work_size=n_q * km.n_support * km.n_features)
    xp, _ = get_xp_and_erfcx(resolved)

    is_dot = km.kernel.kind in ("linear", "poly", "sigmoid")
    delta_loss = -1.0 if is_dot else 2.0
    delta_gain = 1.0 if is_dot else -2.0

    sv_xp = xp.asarray(km.support_vectors, dtype=xp.float64)  # (n_sv, L * A)
    dc_xp = xp.asarray(km.dual_coef, dtype=xp.float64)  # (C, n_sv)
    intercept_host = km.intercept
    q_oh_all = onehot_encode_sequence(q_codes, alphabet=alphabet, dtype=np.float64)

    deltas = np.zeros((n_q, km.n_outputs, a_size, seq_len), dtype=np.float64)
    p_idx = np.arange(seq_len)[None, :]
    apply_link = space == "output" and km.output_link.kind != "identity"

    for start in range(0, n_q, batch_size):
        end = min(start + batch_size, n_q)
        b_n = end - start
        q_oh_b = xp.asarray(q_oh_all[start:end], dtype=xp.float64)  # (B, L * A)
        q_c_b = q_codes[start:end]  # host uint8 (B, L)

        # Exact per-sequence match counts via 1 GEMM!
        matches = q_oh_b @ sv_xp.T  # (B, n_sv)
        u = matches if is_dot else xp.maximum(2.0 * (float(seq_len) - matches), 0.0)
        u_loss = u + delta_loss if is_dot else xp.maximum(u + delta_loss, 0.0)
        u_gain = u + delta_gain if is_dot else xp.maximum(u + delta_gain, 0.0)

        k_ref, _ = _kernel_g_and_deriv_xp(km.kernel, u, xp)
        k_loss, _ = _kernel_g_and_deriv_xp(km.kernel, u_loss, xp)
        k_gain, _ = _kernel_g_and_deriv_xp(km.kernel, u_gain, xp)

        dk_loss = k_loss - k_ref  # (B, n_sv)
        dk_gain = k_gain - k_ref  # (B, n_sv)
        f_ref_host = to_host(k_ref @ dc_xp.T) + intercept_host[None, :] if apply_link else None

        row_b = np.arange(b_n)[:, None]
        for c in range(km.n_outputs):
            dc_c = dc_xp[c][None, :]
            m_loss = to_host((dk_loss * dc_c) @ sv_xp).reshape(b_n, seq_len, a_size)
            m_gain = to_host((dk_gain * dc_c) @ sv_xp).reshape(b_n, seq_len, a_size)

            ref_loss = m_loss[row_b, p_idx, q_c_b]  # (B, L)
            delta_lin = ref_loss[:, None, :] + np.swapaxes(m_gain, 1, 2)  # (B, A, L)
            delta_lin[row_b, q_c_b, p_idx] = 0.0

            if apply_link:
                assert f_ref_host is not None
                f_ref_c = f_ref_host[:, c]
                y_ref = km.output_link.apply(f_ref_c)[:, None, None]
                y_mut = km.output_link.apply(f_ref_c[:, None, None] + delta_lin)
                d_out = y_mut - y_ref
                d_out[row_b, q_c_b, p_idx] = 0.0
                deltas[start:end, c] = d_out
            else:
                deltas[start:end, c] = delta_lin

    if km.squeeze_output and km.n_outputs == 1:
        deltas = deltas[:, 0, :, :]
        return deltas[0] if was_single else deltas
    return deltas[0] if was_single else deltas


def explain_sequence(
    model: Any,
    sequences: str | Sequence[str] | np.ndarray,
    *,
    alphabet: str = "ACGT",
    mode: SequenceMode = "importance",
    reference: str | Sequence[str] | Sequence[Sequence[str]] | np.ndarray | None = "uniform",
    n_shuffles: int = 10,
    random_state: int = 42,
    space: AttrSpace = "output",
    output: Literal["auto", "margin", "probability"] = "auto",
    backend: BackendName = "auto",
    batch_size: int = 512,
) -> np.ndarray:
    """Exact single-pass DeepLIFT / GkmExplain sequence attribution ``[N, A, L]`` for any alphabet.

    Uses batched BLAS GEMMs across queries/references (NumPy CPU or CuPy CUDA GPU).
    Supports ``reference="uniform"`` (analytical uniform expectation, exact zero-mean
    hypotheticals for TF-MoDISco), ``reference="dinuc_shuffle"`` (Altschul–Erickson
    dinucleotide shuffles), or concrete WT / background reference sequences.
    """
    if mode not in ("importance", "hypothetical"):
        raise ValueError(f"mode must be 'importance' or 'hypothetical', got {mode!r}.")
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}.")

    km = to_kernel_model(model, output=output)
    if km.kernel.feature_weights is not None or km.input_transform is not None:
        raise ValueError(
            "explain_sequence requires unweighted one-hot sequences without input scaling."
        )

    a_size = len(alphabet)
    seq_len = _validate_sv_onehot(km, a_size)
    q_codes = encode_sequence(sequences, alphabet=alphabet)
    was_single = isinstance(sequences, str) or (
        isinstance(sequences, np.ndarray) and sequences.ndim == 1
    )
    n_q = q_codes.shape[0]
    if q_codes.shape[1] != seq_len:
        raise ValueError(f"Sequence length {q_codes.shape[1]} != model seq_len {seq_len}.")

    is_dot = km.kernel.kind in ("linear", "poly", "sigmoid")
    p_idx = np.arange(seq_len)[None, :]
    apply_link = space == "output" and km.output_link.kind != "identity"
    q_oh_all = onehot_encode_sequence(q_codes, alphabet=alphabet, dtype=np.float64)

    # Uniform baseline path
    if reference is None or (isinstance(reference, str) and reference == "uniform"):
        resolved = resolve_backend(backend, work_size=n_q * km.n_support * km.n_features)
        xp, _ = get_xp_and_erfcx(resolved)
        sv_xp = xp.asarray(km.support_vectors, dtype=xp.float64)
        dc_xp = xp.asarray(km.dual_coef, dtype=xp.float64)

        u0_scalar = (
            float(seq_len) / float(a_size)
            if is_dot
            else 2.0 * float(seq_len) * float(a_size - 1) / float(a_size)
        )
        u0_xp = xp.full((1, km.n_support), u0_scalar, dtype=xp.float64)
        k0_xp, _ = _kernel_g_and_deriv_xp(km.kernel, u0_xp, xp)
        f0_host = to_host(k0_xp @ dc_xp.T)[0] + km.intercept  # (C,)

        hyp_all = np.empty((n_q, km.n_outputs, a_size, seq_len), dtype=np.float64)
        for start in range(0, n_q, batch_size):
            end = min(start + batch_size, n_q)
            b_n = end - start
            q_oh_b = xp.asarray(q_oh_all[start:end], dtype=xp.float64)
            matches = q_oh_b @ sv_xp.T  # (B, n_sv)
            u_x = matches if is_dot else xp.maximum(2.0 * (float(seq_len) - matches), 0.0)
            mult = _secant_multiplier_xp(km.kernel, u_x, u0_xp, xp)  # (B, n_sv)

            if apply_link:
                k_x, _ = _kernel_g_and_deriv_xp(km.kernel, u_x, xp)
                f_x_host = to_host(k_x @ dc_xp.T) + km.intercept[None, :]  # (B, C)
                scale_host = km.output_link.rescale_multiplier(f_x_host, f0_host[None, :])
            else:
                scale_host = None

            for c in range(km.n_outputs):
                g_mat = to_host((mult * dc_xp[c][None, :]) @ sv_xp).reshape(b_n, seq_len, a_size)
                g_mat = np.swapaxes(g_mat, 1, 2)  # (B, A, L)
                g_mean = np.mean(g_mat, axis=1, keepdims=True)
                hyp_c = (g_mat - g_mean) if is_dot else -2.0 * (g_mat - g_mean)
                if scale_host is not None:
                    hyp_c = hyp_c * scale_host[:, c, None, None]
                hyp_all[start:end, c] = hyp_c
    else:
        # Concrete reference sequences: normalize to uint8[N, K, L]
        if isinstance(reference, str) and reference == "dinuc_shuffle":
            ref_codes_3d = dinuc_shuffle(
                q_codes, alphabet=alphabet, n_shuffles=n_shuffles, random_state=random_state
            )
            assert isinstance(ref_codes_3d, np.ndarray)
        elif isinstance(reference, str):
            r_c = encode_sequence([reference], alphabet=alphabet)
            ref_codes_3d = np.broadcast_to(r_c[None, :, :], (n_q, 1, seq_len)).copy()
        elif isinstance(reference, np.ndarray) and reference.ndim == 3:
            ref_codes_3d = np.asarray(reference, dtype=np.uint8)
        else:
            ref_list = list(reference)  # type: ignore[arg-type]
            if ref_list and isinstance(ref_list[0], str):
                r_c = encode_sequence(ref_list, alphabet=alphabet)  # type: ignore[arg-type]
                if r_c.shape[0] == n_q:
                    ref_codes_3d = r_c[:, None, :]
                else:
                    ref_codes_3d = np.broadcast_to(r_c[None, :, :], (n_q, r_c.shape[0], seq_len)).copy()
            else:
                flat = [s for sub in ref_list for s in sub]  # type: ignore[union-attr]
                k_per_q = len(ref_list[0])  # type: ignore[arg-type]
                ref_codes_3d = encode_sequence(flat, alphabet=alphabet).reshape(n_q, k_per_q, seq_len)

        n_ref = ref_codes_3d.shape[1]
        n_pairs = n_q * n_ref
        resolved = resolve_backend(backend, work_size=n_pairs * km.n_support * km.n_features)
        xp, _ = get_xp_and_erfcx(resolved)
        sv_xp = xp.asarray(km.support_vectors, dtype=xp.float64)
        dc_xp = xp.asarray(km.dual_coef, dtype=xp.float64)

        q_oh_flat = np.repeat(q_oh_all, n_ref, axis=0)
        r_codes_flat = ref_codes_3d.reshape(n_pairs, seq_len)
        r_oh_flat = onehot_encode_sequence(r_codes_flat, alphabet=alphabet, dtype=np.float64)

        hyp_pairs = np.empty((n_pairs, km.n_outputs, a_size, seq_len), dtype=np.float64)
        for start in range(0, n_pairs, batch_size):
            end = min(start + batch_size, n_pairs)
            b_n = end - start
            qx_b = xp.asarray(q_oh_flat[start:end], dtype=xp.float64)
            rx_b = xp.asarray(r_oh_flat[start:end], dtype=xp.float64)
            rc_b = r_codes_flat[start:end]  # host uint8 (B, L)

            m_x = qx_b @ sv_xp.T
            m_r = rx_b @ sv_xp.T
            u_x = m_x if is_dot else xp.maximum(2.0 * (float(seq_len) - m_x), 0.0)
            u_r = m_r if is_dot else xp.maximum(2.0 * (float(seq_len) - m_r), 0.0)
            mult = _secant_multiplier_xp(km.kernel, u_x, u_r, xp)

            if apply_link:
                k_x, _ = _kernel_g_and_deriv_xp(km.kernel, u_x, xp)
                k_r, _ = _kernel_g_and_deriv_xp(km.kernel, u_r, xp)
                fx_h = to_host(k_x @ dc_xp.T) + km.intercept[None, :]
                fr_h = to_host(k_r @ dc_xp.T) + km.intercept[None, :]
                scale_host = km.output_link.rescale_multiplier(fx_h, fr_h)
            else:
                scale_host = None

            row_b = np.arange(b_n)[:, None]
            for c in range(km.n_outputs):
                g_mat = to_host((mult * dc_xp[c][None, :]) @ sv_xp).reshape(b_n, seq_len, a_size)
                g_mat = np.swapaxes(g_mat, 1, 2)  # (B, A, L)
                g_ref = g_mat[row_b, rc_b, p_idx][:, None, :]  # (B, 1, L)
                hyp_c = (g_mat - g_ref) if is_dot else -2.0 * (g_mat - g_ref)
                if scale_host is not None:
                    hyp_c = hyp_c * scale_host[:, c, None, None]
                hyp_pairs[start:end, c] = hyp_c

        hyp_all = hyp_pairs.reshape(n_q, n_ref, km.n_outputs, a_size, seq_len).mean(axis=1)

    if mode == "importance":
        imp = np.zeros_like(hyp_all)
        row_q = np.arange(n_q)[:, None]
        for c in range(km.n_outputs):
            imp[row_q, c, q_codes, p_idx] = hyp_all[row_q, c, q_codes, p_idx]
        result = imp
    else:
        result = hyp_all

    if km.squeeze_output and km.n_outputs == 1:
        result = result[:, 0, :, :]
        return result[0] if was_single else result
    return result[0] if was_single else result
