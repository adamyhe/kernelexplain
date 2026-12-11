"""Biological sequence example: DNA core promoter motif recovery (RBF SVR).

Trains a position-specific RBF SVR on 40 bp DNA promoter sequences containing planted
activating motifs (TATA-box ``TATAAA`` at pos 6..11 and Initiator ``TCAGT`` at pos 24..28)
and a repressive motif (``GCGCGC`` at pos 15..20), then demonstrates:
- Exact single-pass ``explain_sequence`` (``"uniform"`` and ``"dinuc_shuffle"`` baselines)
- Exact single-pass ``ism_sequence`` (100x+ faster than brute-force 3*L mutagenesis)
- Exact base-pair motif recovery and publication-ready visualization
"""

from __future__ import annotations

import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import r2_score
from sklearn.svm import SVR

import kernelexplain as ke

ALPHABET = "ACGT"
SEQ_LEN = 40
MOTIFS = {
    "TATA": (6, "TATAAA", +2.5),
    "REPR": (15, "GCGCGC", -1.8),
    "INR": (24, "TCAGT", +1.6),
}


def _generate_promoter_dataset(n: int, seed: int = 42) -> tuple[list[str], np.ndarray]:
    rng = np.random.default_rng(seed)
    chars = np.array(list(ALPHABET))
    seqs: list[str] = []
    y = np.zeros(n, dtype=np.float64)

    for i in range(n):
        arr = chars[rng.integers(0, 4, size=SEQ_LEN)]
        score = 0.0
        for pos, motif, weight in MOTIFS.values():
            if rng.random() < 0.55:
                # Plant motif with occasional 1-bp mismatch so SVR learns partial matches too
                m_chars = list(motif)
                if rng.random() < 0.25:
                    mut_p = int(rng.integers(len(m_chars)))
                    m_chars[mut_p] = str(chars[rng.integers(0, 4)])
                arr[pos : pos + len(motif)] = m_chars
                n_match = sum(arr[pos + k] == motif[k] for k in range(len(motif)))
                score += weight * (n_match / len(motif)) ** 2
        seqs.append("".join(arr))
        y[i] = score + rng.normal(0.0, 0.2)
    return seqs, y


def _brute_force_ism(model: SVR, seqs: list[str]) -> np.ndarray:
    n_q = len(seqs)
    base = model.predict(ke.onehot_encode_sequence(seqs, alphabet=ALPHABET))
    out = np.zeros((n_q, 4, SEQ_LEN), dtype=np.float64)
    for i, s in enumerate(seqs):
        muts = []
        coords = []
        for p in range(SEQ_LEN):
            for b_idx, ch in enumerate(ALPHABET):
                if ch != s[p]:
                    muts.append(s[:p] + ch + s[p + 1 :])
                    coords.append((b_idx, p))
        preds = model.predict(ke.onehot_encode_sequence(muts, alphabet=ALPHABET))
        for (b_idx, p), pred in zip(coords, preds):
            out[i, b_idx, p] = pred - base[i]
    return out


def main() -> None:
    seqs_all, y_all = _generate_promoter_dataset(n=2500, seed=42)
    seqs_tr, seqs_te = seqs_all[:2000], seqs_all[2000:]
    y_tr, y_te = y_all[:2000], y_all[2000:]

    x_tr = ke.onehot_encode_sequence(seqs_tr, alphabet=ALPHABET)
    x_te = ke.onehot_encode_sequence(seqs_te, alphabet=ALPHABET)

    svr = SVR(kernel="rbf", C=5.0, gamma=1.0 / (2.0 * SEQ_LEN)).fit(x_tr, y_tr)
    r2 = float(r2_score(y_te, svr.predict(x_te)))
    n_sv = int(svr.support_vectors_.shape[0])
    print(f"DNA Promoter RBF-SVR: test R^2={r2:.4f}, n_sv={n_sv}, seq_len={SEQ_LEN}")

    # Test single-pass ISM vs brute-force mutagenesis on 50 test sequences
    sub_seqs = seqs_te[:50]
    _ = ke.ism_sequence(svr, sub_seqs[:4], alphabet=ALPHABET, backend="cpu")
    t0 = time.perf_counter()
    ism_ke = ke.ism_sequence(svr, sub_seqs, alphabet=ALPHABET, backend="cpu")
    t_ism_ke = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    ism_bf = _brute_force_ism(svr, sub_seqs)
    t_ism_bf = (time.perf_counter() - t0) * 1000.0

    print(
        f"Single-pass ISM (50 seqs): kernelexplain={t_ism_ke:5.1f} ms | "
        f"brute-force={t_ism_bf:7.1f} ms ({t_ism_bf / t_ism_ke:.1f}x faster) | "
        f"max |diff|={np.max(np.abs(ism_ke - ism_bf)):.2e}"
    )

    # Construct a canonical test promoter containing all 3 motifs and explain it
    rng = np.random.default_rng(0)
    canon_arr = np.array(list(ALPHABET))[rng.integers(0, 4, size=SEQ_LEN)]
    for pos, motif, _ in MOTIFS.values():
        canon_arr[pos : pos + len(motif)] = list(motif)
    canon_seq = "".join(canon_arr)

    imp_unif = ke.explain_sequence(svr, canon_seq, alphabet=ALPHABET, mode="importance", reference="uniform")
    imp_shuf = ke.explain_sequence(
        svr, canon_seq, alphabet=ALPHABET, mode="importance", reference="dinuc_shuffle", n_shuffles=20
    )
    ism_canon = ke.ism_sequence(svr, canon_seq, alphabet=ALPHABET)

    per_pos_unif = imp_unif.sum(axis=0)
    per_pos_shuf = imp_shuf.sum(axis=0)
    per_pos_ism = -ism_canon.mean(axis=0)  # positive when mutating away lowers activity

    print("\nRecovered motif sum of attributions (uniform baseline | dinuc_shuffle):")
    for name, (pos, motif, true_w) in MOTIFS.items():
        s_u = float(per_pos_unif[pos : pos + len(motif)].sum())
        s_s = float(per_pos_shuf[pos : pos + len(motif)].sum())
        print(f"  {name:4s} ({motif} @ {pos:2d}..{pos+len(motif)-1:2d}, true={true_w:+.1f}): uniform={s_u:+.3f} | dinuc={s_s:+.3f}")

    # Plot base-pair attribution profile
    out_dir = Path(__file__).resolve().parent.parent / "benchmarks" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 3.6), dpi=150)
    positions = np.arange(SEQ_LEN)
    ax.bar(positions - 0.2, per_pos_unif, width=0.4, label="explain_sequence (uniform)", color="#1f77b4")
    ax.bar(positions + 0.2, per_pos_shuf, width=0.4, label="explain_sequence (20x dinuc_shuffle)", color="#ff7f0e")
    ax.plot(positions, per_pos_ism, "k.-", lw=1.2, label="-mean ISM delta")

    for name, (pos, motif, true_w) in MOTIFS.items():
        color = "#d4edda" if true_w > 0 else "#f8d7da"
        ax.axvspan(pos - 0.5, pos + len(motif) - 0.5, color=color, alpha=0.55, zorder=0)
        ax.text(pos + len(motif) / 2 - 0.5, ax.get_ylim()[1] * 0.9, f"{name}\n({motif})", ha="center", va="top", fontsize=8, fontweight="bold")

    ax.axhline(0.0, color="gray", lw=0.8)
    ax.set_xticks(positions)
    ax.set_xticklabels(list(canon_seq), fontsize=8, family="monospace")
    ax.set_xlabel("DNA sequence position (40 bp)")
    ax.set_ylabel("Attribution score")
    ax.set_title("Single-Pass DNA Promoter Motif Recovery (RBF SVR)")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    out_path = out_dir / "dna_promoter_motifs.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved plot to {out_path}")


if __name__ == "__main__":
    main()
