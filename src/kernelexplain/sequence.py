"""Exact single-pass sequence attribution (DeepLIFT / hypothetical) and ISM for any alphabet."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

import numpy as np

from kernelexplain.adapters import to_kernel_model
from kernelexplain.ir import KernelModel
from kernelexplain.kernels import AttrSpace, _kernel_g_and_deriv, _secant_multiplier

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


def _decode_sv_onehot(km: KernelModel, alphabet_size: int) -> np.ndarray:
    """Decode position-major one-hot support vectors ``[n_sv, L * A]`` into ``uint8[n_sv, L]``."""
    if km.n_features % alphabet_size != 0:
        raise ValueError(
            f"Model n_features={km.n_features} is not divisible by alphabet_size={alphabet_size}."
        )
    seq_len = km.n_features // alphabet_size
    sv_3d = km.support_vectors.reshape(km.n_support, seq_len, alphabet_size)
    codes = np.argmax(sv_3d, axis=2).astype(np.uint8)
    # Verify support vectors are clean 0/1 one-hot rows
    row_sums = np.sum(sv_3d, axis=2)
    max_vals = np.max(sv_3d, axis=2)
    if not (np.allclose(row_sums, 1.0, atol=1e-6) and np.allclose(max_vals, 1.0, atol=1e-6)):
        raise ValueError(
            "sequence attribution/ISM requires position-major one-hot support vectors (shape [n_sv, L*A])."
        )
    return codes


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
) -> np.ndarray:
    """Exact single-pass *in silico* mutagenesis ``[N, A, L]`` for any one-hot kernel machine.

    Exploits the fact that a single-position mutation changes a support vector's scalar
    kernel argument ``u_i`` by only two non-zero shifts (``delta_loss`` when ``sv[i, p] == x_p``,
    ``delta_gain`` when ``sv[i, p] == b``), achieving exact ISM in a single pass for **all**
    7 kernel types (RBF, Laplacian, Linear, Polynomial, Sigmoid, Rational Quadratic, Matérn).
    """
    km = to_kernel_model(model, output=output)
    if km.kernel.feature_weights is not None or km.input_transform is not None:
        raise ValueError("ism_sequence requires unweighted one-hot sequences without input scaling.")
    a_size = len(alphabet)
    sv_codes = _decode_sv_onehot(km, a_size)
    q_codes = encode_sequence(sequences, alphabet=alphabet)
    was_single = isinstance(sequences, str) or (
        isinstance(sequences, np.ndarray) and sequences.ndim == 1
    )
    n_q, seq_len = q_codes.shape
    if seq_len != sv_codes.shape[1]:
        raise ValueError(f"Sequence length {seq_len} != model seq_len {sv_codes.shape[1]}.")

    is_dot = km.kernel.kind in ("linear", "poly", "sigmoid")
    delta_loss = -1.0 if is_dot else 2.0
    delta_gain = 1.0 if is_dot else -2.0

    # Precompute one-hot indicator [n_sv, A, L] for fast matmul accumulation
    sv_oh = km.support_vectors.reshape(km.n_support, seq_len, a_size)  # (n_sv, L, A)
    sv_oh_flat = np.ascontiguousarray(sv_oh.reshape(km.n_support, seq_len * a_size))

    deltas = np.zeros((n_q, km.n_outputs, a_size, seq_len), dtype=np.float64)
    for j in range(n_q):
        matches = np.sum(sv_codes == q_codes[j : j + 1, :], axis=1).astype(np.float64)
        u = matches if is_dot else 2.0 * (float(seq_len) - matches)
        k_ref, _ = _kernel_g_and_deriv(km.kernel, u)
        k_loss, _ = _kernel_g_and_deriv(km.kernel, np.maximum(u + delta_loss, 0.0) if not is_dot else u + delta_loss)
        k_gain, _ = _kernel_g_and_deriv(km.kernel, np.maximum(u + delta_gain, 0.0) if not is_dot else u + delta_gain)

        w_loss = km.dual_coef * (k_loss - k_ref)[None, :]  # (C, n_sv)
        w_gain = km.dual_coef * (k_gain - k_ref)[None, :]  # (C, n_sv)

        # Accumulate M_loss[C, L, A] and M_gain[C, L, A] via two tiny matmuls
        m_loss = (w_loss @ sv_oh_flat).reshape(km.n_outputs, seq_len, a_size)
        m_gain = (w_gain @ sv_oh_flat).reshape(km.n_outputs, seq_len, a_size)

        p_idx = np.arange(seq_len)
        ref_loss = m_loss[:, p_idx, q_codes[j]]  # (C, L)
        delta_lin = ref_loss[:, None, :] + np.swapaxes(m_gain, 1, 2)  # (C, A, L)
        delta_lin[:, q_codes[j], p_idx] = 0.0

        if space == "output" and km.output_link.kind != "identity":
            f_ref = km.dual_coef @ k_ref + km.intercept  # (C,)
            y_ref = km.output_link.apply(f_ref)[:, None, None]
            y_mut = km.output_link.apply(f_ref[:, None, None] + delta_lin)
            d_out = y_mut - y_ref
            d_out[:, q_codes[j], p_idx] = 0.0
            deltas[j] = d_out
        else:
            deltas[j] = delta_lin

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
) -> np.ndarray:
    """Exact single-pass DeepLIFT / GkmExplain sequence attribution ``[N, A, L]`` for any alphabet.

    Supports ``reference="uniform"`` (analytical uniform expectation, exact zero-mean
    hypotheticals for TF-MoDISco), ``reference="dinuc_shuffle"`` (Altschul–Erickson
    dinucleotide shuffles), or concrete WT / background reference sequences.
    """
    if mode not in ("importance", "hypothetical"):
        raise ValueError(f"mode must be 'importance' or 'hypothetical', got {mode!r}.")
    km = to_kernel_model(model, output=output)
    if km.kernel.feature_weights is not None or km.input_transform is not None:
        raise ValueError(
            "explain_sequence requires unweighted one-hot sequences without input scaling."
        )

    a_size = len(alphabet)
    sv_codes = _decode_sv_onehot(km, a_size)
    q_codes = encode_sequence(sequences, alphabet=alphabet)
    was_single = isinstance(sequences, str) or (
        isinstance(sequences, np.ndarray) and sequences.ndim == 1
    )
    n_q, seq_len = q_codes.shape
    if seq_len != sv_codes.shape[1]:
        raise ValueError(f"Sequence length {seq_len} != model seq_len {sv_codes.shape[1]}.")

    is_dot = km.kernel.kind in ("linear", "poly", "sigmoid")
    sv_oh_flat = np.ascontiguousarray(km.support_vectors)  # (n_sv, L * A)
    p_idx = np.arange(seq_len)

    # Uniform baseline path
    if reference is None or (isinstance(reference, str) and reference == "uniform"):
        u0_scalar = (
            float(seq_len) / float(a_size)
            if is_dot
            else 2.0 * float(seq_len) * float(a_size - 1) / float(a_size)
        )
        u0 = np.full(km.n_support, u0_scalar, dtype=np.float64)
        k0, _ = _kernel_g_and_deriv(km.kernel, u0)
        f0 = km.dual_coef @ k0 + km.intercept  # (C,)

        hyp_all = np.zeros((n_q, km.n_outputs, a_size, seq_len), dtype=np.float64)
        for j in range(n_q):
            matches = np.sum(sv_codes == q_codes[j : j + 1, :], axis=1).astype(np.float64)
            u_x = matches if is_dot else 2.0 * (float(seq_len) - matches)
            mult = _secant_multiplier(km.kernel, u_x, u0)  # (n_sv,)
            # g_mat[C, L, A]: sum_{i: sv[i,p]=a} alpha[c,i] * mult[i]
            g_mat = ((km.dual_coef * mult[None, :]) @ sv_oh_flat).reshape(km.n_outputs, seq_len, a_size)
            g_mat = np.swapaxes(g_mat, 1, 2)  # (C, A, L)
            g_mean = np.mean(g_mat, axis=1, keepdims=True)  # (C, 1, L)
            # For dot: delta_h(b, a) = I[b==a] - 1/A => hyp[c, b, p] = g_mat[c, b, p] - mean_a g_mat
            # For L2/L1: delta_h(b, a) = 2*(1/A - I[b==a]) => hyp[c, b, p] = -2 * (g_mat - mean_a g_mat)
            hyp = (g_mat - g_mean) if is_dot else -2.0 * (g_mat - g_mean)

            if space == "output" and km.output_link.kind != "identity":
                k_x, _ = _kernel_g_and_deriv(km.kernel, u_x)
                f_x = km.dual_coef @ k_x + km.intercept
                scale = km.output_link.rescale_multiplier(f_x, f0)
                hyp = hyp * scale[:, None, None]
            hyp_all[j] = hyp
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
                # Nested [N, K]
                flat = [s for sub in ref_list for s in sub]  # type: ignore[union-attr]
                k_per_q = len(ref_list[0])  # type: ignore[arg-type]
                ref_codes_3d = encode_sequence(flat, alphabet=alphabet).reshape(n_q, k_per_q, seq_len)

        n_ref = ref_codes_3d.shape[1]
        hyp_all = np.zeros((n_q, km.n_outputs, a_size, seq_len), dtype=np.float64)
        for j in range(n_q):
            m_x = np.sum(sv_codes == q_codes[j : j + 1, :], axis=1).astype(np.float64)
            u_x = m_x if is_dot else 2.0 * (float(seq_len) - m_x)
            k_x, _ = _kernel_g_and_deriv(km.kernel, u_x)
            f_x = km.dual_coef @ k_x + km.intercept

            acc = np.zeros((km.n_outputs, a_size, seq_len), dtype=np.float64)
            for k in range(n_ref):
                r_row = ref_codes_3d[j, k]
                m_r = np.sum(sv_codes == r_row[None, :], axis=1).astype(np.float64)
                u_r = m_r if is_dot else 2.0 * (float(seq_len) - m_r)
                mult = _secant_multiplier(km.kernel, u_x, u_r)
                g_mat = ((km.dual_coef * mult[None, :]) @ sv_oh_flat).reshape(
                    km.n_outputs, seq_len, a_size
                )
                g_mat = np.swapaxes(g_mat, 1, 2)  # (C, A, L)
                g_ref = g_mat[:, r_row, p_idx][:, None, :]  # (C, 1, L)
                # dot: delta_h = I[b==a] - I[r_p==a] => g_mat - g_ref
                # L2/L1: delta_h = 2*(I[r_p==a] - I[b==a]) => -2*(g_mat - g_ref)
                hyp_k = (g_mat - g_ref) if is_dot else -2.0 * (g_mat - g_ref)
                if space == "output" and km.output_link.kind != "identity":
                    k_r, _ = _kernel_g_and_deriv(km.kernel, u_r)
                    f_r = km.dual_coef @ k_r + km.intercept
                    scale = km.output_link.rescale_multiplier(f_x, f_r)
                    hyp_k = hyp_k * scale[:, None, None]
                acc += hyp_k
            hyp_all[j] = acc / float(n_ref)

    if mode == "importance":
        imp = np.zeros_like(hyp_all)
        for j in range(n_q):
            imp[j, :, q_codes[j], p_idx] = hyp_all[j, :, q_codes[j], p_idx]
        result = imp
    else:
        result = hyp_all

    if km.squeeze_output and km.n_outputs == 1:
        result = result[:, 0, :, :]
        return result[0] if was_single else result
    return result[0] if was_single else result
