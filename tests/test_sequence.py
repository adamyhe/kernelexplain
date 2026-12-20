"""Tests for sequence attribution (DNA & protein), dinuc_shuffle, and single-pass ISM."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.kernel_ridge import KernelRidge

import kernelexplain as ke
from kernelexplain import KernelModel, KernelSpec


def _brute_force_ism(km: KernelModel, seq: str, alphabet: str) -> np.ndarray:
    a_size = len(alphabet)
    seq_len = len(seq)
    base_score = float(km.predict(ke.onehot_encode_sequence([seq], alphabet=alphabet))[0])
    out = np.zeros((a_size, seq_len), dtype=np.float64)
    for p in range(seq_len):
        for b_idx, ch in enumerate(alphabet):
            mut = seq[:p] + ch + seq[p + 1 :]
            mut_score = float(km.predict(ke.onehot_encode_sequence([mut], alphabet=alphabet))[0])
            out[b_idx, p] = mut_score - base_score
    return out


@pytest.mark.parametrize(
    "kernel",
    [
        KernelSpec(kind="rbf", gamma=0.12),
        KernelSpec(kind="laplacian", gamma=0.12),
        KernelSpec(kind="linear", scale=0.8),
        KernelSpec(kind="poly", gamma=0.15, coef0=1.0, degree=3),
        KernelSpec(kind="sigmoid", gamma=0.1, coef0=-0.2),
        KernelSpec(kind="rational_quadratic", length_scale=3.0, alpha=2.0),
        KernelSpec(kind="matern", length_scale=3.5, nu=1.5),
    ],
)
def test_sequence_ism_and_explain_all_kernels_dna(kernel: KernelSpec) -> None:
    rng = np.random.default_rng(17)
    n_sv, seq_len = 50, 10
    sv_codes = rng.integers(0, 4, size=(n_sv, seq_len), dtype=np.uint8)
    sv_oh = ke.onehot_encode_sequence(sv_codes, alphabet="ACGT")
    km = KernelModel(
        support_vectors=sv_oh,
        dual_coef=rng.normal(0.0, 0.5, size=(1, n_sv)),
        intercept=np.array([0.2]),
        kernel=kernel,
        output_link=ke.OutputLink(kind="expm1", y_scale=0.5, y_center=0.1),
    )

    seqs = ["TTATATAAGG", "CCTCAGTCGC"]

    # 1. Exact single-pass ISM matches brute-force mutagenesis across ALL 7 kernels!
    ism = ke.ism_sequence(km, seqs, alphabet="ACGT")
    assert ism.shape == (2, 4, 10)
    np.testing.assert_allclose(ism[0], _brute_force_ism(km, seqs[0], "ACGT"), rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(ism[1], _brute_force_ism(km, seqs[1], "ACGT"), rtol=1e-10, atol=1e-10)

    # 2. Uniform baseline: exact completeness & zero-mean hypotheticals
    base = ke.uniform_sequence_baseline(km, alphabet="ACGT")
    preds = km.predict(ke.onehot_encode_sequence(seqs, alphabet="ACGT"))
    imp = ke.explain_sequence(km, seqs, alphabet="ACGT", mode="importance", reference="uniform")
    hyp = ke.explain_sequence(km, seqs, alphabet="ACGT", mode="hypothetical", reference="uniform")
    np.testing.assert_allclose(imp.sum(axis=(1, 2)), preds - base, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(hyp.mean(axis=1), 0.0, atol=1e-12)

    # 3. WT vs single-base mutant == exact ISM delta
    wt = seqs[0]
    mut = wt[:3] + "G" + wt[4:]
    imp_wt = ke.explain_sequence(km, [mut], alphabet="ACGT", mode="importance", reference=wt)[0]
    assert imp_wt[2, 3] == pytest.approx(ism[0, 2, 3], rel=1e-10, abs=1e-10)

    # 4. Dinucleotide shuffle completeness
    shufs = ke.dinuc_shuffle(seqs, alphabet="ACGT", n_shuffles=6, random_state=5)
    assert isinstance(shufs, list)
    ref_means = np.array(
        [km.predict(ke.onehot_encode_sequence(shufs[i], alphabet="ACGT")).mean() for i in range(2)]
    )
    imp_shuf = ke.explain_sequence(
        km, seqs, alphabet="ACGT", mode="importance", reference="dinuc_shuffle", n_shuffles=6, random_state=5
    )
    np.testing.assert_allclose(imp_shuf.sum(axis=(1, 2)), preds - ref_means, rtol=1e-10, atol=1e-10)

    # 5. Exact CuPy GPU parity for ism_sequence and explain_sequence (uniform & dinuc_shuffle)
    if ke.cupy_available():
        np.testing.assert_allclose(
            ke.ism_sequence(km, seqs, alphabet="ACGT", backend="cupy"), ism, rtol=1e-11, atol=1e-11
        )
        np.testing.assert_allclose(
            ke.ism_sequence(km, seqs, alphabet="ACGT", backend="cupy", dtype="float32"),
            ism,
            rtol=1e-4,
            atol=1e-5,
        )
        np.testing.assert_allclose(
            ke.explain_sequence(km, seqs, alphabet="ACGT", mode="hypothetical", backend="cupy"),
            hyp,
            rtol=1e-11,
            atol=1e-11,
        )
        np.testing.assert_allclose(
            ke.explain_sequence(
                km, seqs, alphabet="ACGT", mode="hypothetical", backend="cupy", dtype="float32"
            ),
            hyp,
            rtol=1e-4,
            atol=1e-5,
        )
        np.testing.assert_allclose(
            ke.explain_sequence(
                km,
                seqs,
                alphabet="ACGT",
                mode="importance",
                reference="dinuc_shuffle",
                n_shuffles=6,
                random_state=5,
                backend="cupy",
            ),
            imp_shuf,
            rtol=1e-11,
            atol=1e-11,
        )
        np.testing.assert_allclose(
            ke.explain_sequence(
                km,
                seqs,
                alphabet="ACGT",
                mode="importance",
                reference="dinuc_shuffle",
                n_shuffles=6,
                random_state=5,
                backend="cupy",
                dtype="float32",
            ),
            imp_shuf,
            rtol=1e-4,
            atol=1e-5,
        )


def test_protein_20aa_sequence_explain_and_ism() -> None:
    aa = "ACDEFGHIKLMNPQRSTVWY"
    rng = np.random.default_rng(23)
    n_train, seq_len = 60, 8
    codes = rng.integers(0, len(aa), size=(n_train, seq_len), dtype=np.uint8)
    x = ke.onehot_encode_sequence(codes, alphabet=aa)
    y = 2.0 * (codes[:, 2] == 0) - 1.5 * (codes[:, 5] == 10) + rng.normal(0, 0.1, n_train)

    krr = KernelRidge(alpha=0.5, kernel="rbf", gamma=0.1)
    krr.fit(x, y)

    q = "MKTAYIAK"
    ism = ke.ism_sequence(krr, q, alphabet=aa)
    assert ism.shape == (20, 8)
    km = ke.from_sklearn(krr)
    np.testing.assert_allclose(ism, _brute_force_ism(km, q, aa), rtol=1e-10, atol=1e-10)

    imp = ke.explain_sequence(krr, q, alphabet=aa, mode="importance", reference="uniform")
    hyp = ke.explain_sequence(krr, q, alphabet=aa, mode="hypothetical", reference="uniform")
    pred = float(krr.predict(ke.onehot_encode_sequence([q], alphabet=aa))[0])
    base = float(ke.uniform_sequence_baseline(krr, alphabet=aa))
    assert float(imp.sum()) == pytest.approx(pred - base, rel=1e-10, abs=1e-10)
    np.testing.assert_allclose(hyp.mean(axis=0), 0.0, atol=1e-12)


@pytest.mark.parametrize(
    ("alphabet", "seq"),
    [
        ("ACGT", "TTATATAAGGCCTCAGTCGCATGCGATCGTAA"),
        ("ACDEFGHIKLMNPQRSTVWY", "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ"),
    ],
)
def test_dinuc_shuffle_invariants_and_reproducibility(alphabet: str, seq: str) -> None:
    from collections import Counter

    shuf1 = ke.dinuc_shuffle(seq, alphabet=alphabet, n_shuffles=12, random_state=7)
    shuf2 = ke.dinuc_shuffle(seq, alphabet=alphabet, n_shuffles=12, random_state=7)
    assert shuf1 == shuf2
    assert len(shuf1) == 12

    ref_dinucs = Counter(seq[i : i + 2] for i in range(len(seq) - 1))
    for s in shuf1:
        assert len(s) == len(seq)
        assert s[0] == seq[0]
        assert s[-1] == seq[-1]
        assert Counter(s[i : i + 2] for i in range(len(s) - 1)) == ref_dinucs
    assert len(set(shuf1)) > 1


def test_dinuc_shuffle_wilson_exact_uniformity_and_large_alphabet() -> None:
    from collections import Counter

    # 1. Enumerate every valid dinucleotide-preserving shuffle for a nontrivial
    # sequence with multiple spanning arborescences and self-loops, then verify
    # Wilson's algorithm samples uniformly over all of them.
    seq = "AACGACGTCA"
    ref_dinucs = Counter(seq[i : i + 2] for i in range(len(seq) - 1))

    valid: set[str] = set()

    def _dfs(path: list[str], remaining: Counter[str]) -> None:
        if len(path) == len(seq):
            if path[-1] == seq[-1]:
                valid.add("".join(path))
            return
        cur = path[-1]
        for nxt in "ACGT":
            edge = cur + nxt
            if remaining[edge] > 0:
                remaining[edge] -= 1
                path.append(nxt)
                _dfs(path, remaining)
                path.pop()
                remaining[edge] += 1

    _dfs([seq[0]], Counter(ref_dinucs))
    assert len(valid) >= 6

    n_draws = 20_000
    draws = ke.dinuc_shuffle(seq, alphabet="ACGT", n_shuffles=n_draws, random_state=123)
    counts = Counter(draws)
    assert set(counts.keys()) == valid
    expected = n_draws / len(valid)
    # Pearson chi-squared goodness-of-fit against exact uniform 1 / |valid|
    chi2 = sum((counts[s] - expected) ** 2 / expected for s in valid)
    df = len(valid) - 1
    assert chi2 < df + 6.0 * np.sqrt(2.0 * df)

    # 2. Weakly connected 20-aa protein (two 10-aa domains linked by a single bridge):
    # naive rejection sampling stalls exponentially here, while Wilson finishes instantly.
    aa = "ACDEFGHIKLMNPQRSTVWY"
    dom1 = aa[:10]
    dom2 = aa[10:]
    clustered_prot = (dom1 * 8) + (dom2 * 8)
    prot_shufs = ke.dinuc_shuffle(clustered_prot, alphabet=aa, n_shuffles=20, random_state=99)
    prot_dinucs = Counter(clustered_prot[i : i + 2] for i in range(len(clustered_prot) - 1))
    assert len(prot_shufs) == 20
    for s in prot_shufs:
        assert len(s) == len(clustered_prot)
        assert s[0] == clustered_prot[0]
        assert s[-1] == clustered_prot[-1]
        assert Counter(s[i : i + 2] for i in range(len(s) - 1)) == prot_dinucs
