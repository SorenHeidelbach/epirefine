"""Placement warnings: the composition measures (composition.py), the warning format (placement_warnings.py) and
the columns of a run; the warnings never change a decision."""
from __future__ import annotations

import json

import numpy as np
import polars as pl
import pytest

from epirefine import composition as C
from epirefine import placement_warnings as PW
from helpers import DECISION_FILES, copy_cache, run_pipeline


def markov_genome(length: int, seed: int, gc: float, order3_skew: float = 0.0) -> np.ndarray:
    """An encoded genome (codes 0-3) from an order-3 Markov chain: base composition gc and, per 3-mer context, a
    random tilt of the next-base probabilities (order3_skew) so that tetranucleotide frequencies differ between
    genomes with the same GC."""
    rng = np.random.default_rng(seed)
    base = np.array([(1 - gc) / 2, gc / 2, gc / 2, (1 - gc) / 2])  # A C G T
    probs = base[None, :] * np.exp(order3_skew * rng.normal(size=(64, 4)))
    probs /= probs.sum(1, keepdims=True)
    cum = probs.cumsum(1)
    u = rng.random(length)
    out = np.empty(length, np.uint8)
    out[:3] = rng.integers(0, 4, 3)
    ctx = (int(out[0]) << 4) | (int(out[1]) << 2) | int(out[2])
    for i in range(3, length):
        b = int(np.searchsorted(cum[ctx], u[i]))
        b = min(b, 3)
        out[i] = b
        ctx = ((ctx << 2) | b) & 63
    return out


@pytest.fixture(scope="module")
def genomes():
    own = markov_genome(1_600_000, seed=3, gc=0.62, order3_skew=0.4)
    foreign = markov_genome(400_000, seed=4, gc=0.62, order3_skew=0.4)  # same GC, other 4-mer preferences
    return own, foreign


def _bin(seq: np.ndarray, contig_len: int):
    codes = [seq[a:a + contig_len] for a in range(0, len(seq), contig_len)]
    codes = [x for x in codes if len(x) >= 4]
    ix = [C.tetra_index(x) for x in codes]
    total = np.sum([np.bincount(x, minlength=C.N_CANON + 1)[:C.N_CANON] for x in ix], axis=0)
    return codes, ix, total


def _m(contig: np.ndarray, b, rng, **kw) -> dict:
    """measure_one of an encoded contig against a bin made by _bin."""
    codes, ix, total = b
    return C.measure_one(contig, C.tetra_index(contig), len(contig), codes, ix, total, rng, **kw)


def test_canonical_index_merges_reverse_complements():
    rng = np.random.default_rng(0)
    s = rng.integers(0, 4, 5000).astype(np.uint8)
    rc = (3 - s)[::-1].copy()
    a, b = C.tetra_index(s), C.tetra_index(rc)
    assert len(np.unique(C._CANON)) == C.N_CANON == 136
    assert np.array_equal(np.bincount(a, minlength=137), np.bincount(b, minlength=137))
    s[100] = 4  # an N removes the four 4-mers that hold it
    assert (C.tetra_index(s) == C.N_CANON).sum() == 4


def test_gc_fraction_counts_acgt_only():
    s = np.array([0, 1, 2, 3, 4, 4, 1, 1], np.uint8)      # A C G T N N C C
    assert C.gc_fraction(s, 0, 8) == pytest.approx(4 / 6)
    assert C.gc_fraction(s, 4, 2) != C.gc_fraction(s, 4, 2)  # only N: NaN


def test_single_contig_bin_gives_windows_along_its_contig():
    rng = np.random.default_rng(1)
    b = _bin(rng.integers(0, 4, 2_000_000).astype(np.uint8), 2_000_000)  # holds 22 disjoint windows of 90 kb
    r = _m(rng.integers(0, 4, 10_000).astype(np.uint8), b, np.random.default_rng(2))
    assert r["assessable"] and r["windows"] == 200 and r["window_length"] == 10_000
    assert np.isfinite(r["gc_z"]) and np.isfinite(r["ratio"])
    # below twice the cap: the whole contig against bin windows of its own length (up to 2 x 50 kb)
    r = _m(rng.integers(0, 4, 90_000).astype(np.uint8), b, np.random.default_rng(2))
    assert (r["window_length"], r["contig_windows"]) == (90_000, 1)
    # from twice the cap: windows of the cap from both
    r = _m(rng.integers(0, 4, 100_000).astype(np.uint8), b, np.random.default_rng(2))
    assert (r["window_length"], r["contig_windows"], r["windows"]) == (50_000, 2, 200)
    assert r["ratio"] == pytest.approx(r["distance"] / r["threshold"])


def test_bin_too_small_is_not_assessable():
    """A bin that cannot hold 20 disjoint windows of the length used is not assessable: no ratio, no GC z."""
    rng = np.random.default_rng(1)
    b = _bin(rng.integers(0, 4, 95_000).astype(np.uint8), 95_000)  # 19 windows of 5 kb
    r = _m(rng.integers(0, 4, 5000).astype(np.uint8), b, np.random.default_rng(0))
    assert not r["assessable"] and r["windows"] == 0 and np.isnan(r["ratio"]) and np.isnan(r["gc_z"])
    assert C.window_length(5000, np.array([95_000])) == 0
    assert C.window_length(5000, np.array([100_000])) == 5000
    assert C.window_length(5000, np.array([50_000, 49_999])) == 0           # 10 + 9
    assert C.window_length(120_000, np.array([1_000_000])) == 50_000       # 20 windows of the cap
    assert C.window_length(90_000, np.array([1_000_000])) == 0             # 11 windows of 90 kb
    # no contig of the bin as long as the contig: no window fits (windows are never shortened)
    b = _bin(rng.integers(0, 4, 240_000).astype(np.uint8), 30_000)
    assert not _m(rng.integers(0, 4, 40_000).astype(np.uint8), b, np.random.default_rng(0))["assessable"]


def test_foreign_is_far_and_own_pieces_inside_the_bin_range(genomes):
    """Pieces held out of the bin's own genome lie beyond the 99th percentile of the bin's windows (ratio > 1) in
    about 1.5% of cases (by construction); pieces of a genome with other 4-mer preferences lie beyond it."""
    own, foreign = genomes
    b = _bin(own[:1_200_000], 60_000)
    held = own[1_200_000:]
    rng = np.random.default_rng(5)
    for L, n in ((5000, 300), (20_000, 150), (50_000, 60), (200_000, 60)):
        own_out = for_out = 0
        for _ in range(n):
            a = int(rng.integers(0, len(held) - L))
            r = _m(held[a:a + L], b, rng)
            assert r["contig_windows"] == (4 if L == 200_000 else 1) and r["window_length"] == min(L, C.MAX_WINDOW)
            own_out += r["ratio"] > 1
            a = int(rng.integers(0, len(foreign) - L))
            for_out += _m(foreign[a:a + L], b, rng)["ratio"] > 1
        assert 100 * own_out / n <= 4.0, (L, own_out)
        assert 100 * for_out / n >= 90.0, (L, for_out)


def test_gc_z_of_own_and_foreign_gc(genomes):
    """GC z against the bin's windows of the same length: own pieces near 0, a genome of other GC far out, with
    its sign."""
    own, _ = genomes
    b = _bin(own[:1_200_000], 60_000)
    z = [_m(own[1_200_000 + k * 20_000:1_200_000 + (k + 1) * 20_000], b, np.random.default_rng(k))["gc_z"]
         for k in range(10)]
    assert max(abs(x) for x in z) < 4
    low = markov_genome(20_000, seed=9, gc=0.45)
    high = markov_genome(20_000, seed=10, gc=0.75)
    assert _m(low, b, np.random.default_rng(0))["gc_z"] < -4 < 4 < _m(high, b, np.random.default_rng(0))["gc_z"]
    # a long contig: the median GC of its windows of the cap
    r = _m(markov_genome(150_000, seed=11, gc=0.45), b, np.random.default_rng(0))
    assert r["contig_windows"] == 3 and r["gc_z"] < -4


def test_long_contig_two_samples(genomes):
    """A contig of 400 kb into a single-contig bin of 1.2 Mb: windows of the cap (50 kb) from both; the median of
    the contig's 8 window distances against the 99th percentile of 200 of the bin's windows."""
    own, foreign = genomes
    b = _bin(own[:1_200_000], 1_200_000)
    held = own[1_200_000:]
    r = _m(held, b, np.random.default_rng(0))
    assert (r["window_length"], r["contig_windows"], r["windows"]) == (50_000, 8, 200)
    assert r["ratio"] < 1.5
    f = _m(foreign, b, np.random.default_rng(0))
    assert f["ratio"] > 2 and f["percentile"] == 100.0
    r = _m(held, b, np.random.default_rng(0), max_window=25_000)
    assert (r["window_length"], r["contig_windows"]) == (25_000, 16)


class _Asm:
    def __init__(self, seqs: dict[str, np.ndarray]):
        self.names = list(seqs)
        self._s = list(seqs.values())
        self.lengths = np.array([len(x) for x in self._s])

    def seq(self, i):
        return self._s[i]


def test_same_result_for_any_thread_count_and_order(genomes):
    own, foreign = genomes
    seqs = {f"b{k}": own[k * 150_000:(k + 1) * 150_000] for k in range(8)}
    seqs.update({f"f{k}": foreign[k * 30_000:(k + 1) * 30_000] for k in range(6)})
    seqs.update({f"o{k}": own[1_300_000 + k * 20_000:1_300_000 + (k + 1) * 20_000] for k in range(6)})
    asm = _Asm(seqs)
    members = {0: list(range(0, 4)), 1: list(range(4, 8))}
    cands = [(8 + k, k % 2) for k in range(12)]
    one = C.composition_measures(asm, cands, members, asm.names, ["A", "B"], seed=1, threads=1)
    four = C.composition_measures(asm, cands, members, asm.names, ["A", "B"], seed=1, threads=4)
    perm = np.random.default_rng(0).permutation(len(cands))
    shuf = C.composition_measures(asm, [cands[i] for i in perm], members, asm.names, ["A", "B"], seed=1, threads=3)
    back = [None] * len(cands)
    for j, i in enumerate(perm):
        back[i] = shuf[j]
    for a, b, c in zip(one, four, back):
        for k in ("ratio", "gc_z", "threshold", "percentile"):
            assert a[k] == b[k] == c[k], k
    other = C.composition_measures(asm, cands, members, asm.names, ["A", "B"], seed=2, threads=1)
    assert any(a["threshold"] != b["threshold"] for a, b in zip(one, other))
    assert all(r["ratio"] > 2 for r in one[:6])    # the foreign contigs
    assert all(r["windows"] == 200 for r in one)


# ---- the warning format ----

def test_warning_items_magnitudes_and_order():
    assert PW.warning_items(3.42, 5.24, 1.83) == ["coverage=3.4x_above_bin", "gc=+5.2sd", "kmer=1.8x_bin_range"]
    assert PW.warning_items(1 / 4.1, -4.31, 0.9) == ["coverage=4.1x_below_bin", "gc=-4.3sd"]
    # the cut-offs: coverage at least 3 either way, |gc z| above 4, k-mer ratio at least 1.5
    assert PW.warning_items(3.0, 4.0, 1.5) == ["coverage=3.0x_above_bin", "kmer=1.5x_bin_range"]
    assert PW.warning_items(1 / 3, -4.0, 1.49) == ["coverage=3.0x_below_bin"]
    assert PW.warning_items(2.99, 3.99, 1.49) == []
    # not assessable (NaN) gives no warning
    assert PW.warning_items(np.nan, np.nan, np.nan) == []
    # other cut-offs
    assert PW.warning_items(2.0, 2.5, 1.1, cut_coverage=2, cut_gc=2, cut_kmer=1.0) == [
        "coverage=2.0x_above_bin", "gc=+2.5sd", "kmer=1.1x_bin_range"]
    assert PW.warning_items(5, 0, np.inf) == ["coverage=5.0x_above_bin", "kmer=infx_bin_range"]


def test_warnings_cell_parses_back():
    items = PW.warning_items(0.2, 6.04, 2.0)
    cell = PW.format_warnings(items)
    assert cell == "coverage=5.0x_below_bin;gc=+6.0sd;kmer=2.0x_bin_range" and " " not in cell
    assert PW.parse_warnings(cell) == {"coverage": "5.0x_below_bin", "gc": "+6.0sd", "kmer": "2.0x_bin_range"}
    assert PW.format_warnings([]) == "" and PW.parse_warnings("") == {}


def test_bin_mean_coverage_length_weighted():
    cov = np.array([10.0, 40.0, 0.0, 7.0, 0.0, 99.0])
    L = np.array([3000, 1000, 5000, 2000, 1000, 500])
    given = np.array([0, 0, 0, 1, 2, -1])
    m = PW.bin_mean_coverage(cov, L, given, 4)
    assert m[0] == pytest.approx((10 * 3000 + 40 * 1000) / 4000)   # the contig with coverage 0 left out
    assert m[1] == 7.0                                                # a single-contig bin: its contig
    assert np.isnan(m[2]) and np.isnan(m[3])                          # no usable coverage; no contig


# ---- in a run ----

WCOLS = ["coverage_fold", "gc_z", "kmer_distance_ratio", "warnings"]
# the context of flags and inclusions (2026-11-27), written with the warnings
CCOLS = ["context_bin", "coverage_ratio", "gc_difference", "host_motifs_methylated", "host_motifs_unmethylated",
         "host_motifs_no_sites"]


def test_warnings_columns_on_placements_only(base_run):
    """On by default: the three magnitudes and the warnings for every placement, empty for other contigs."""
    t = base_run.table("contig_decisions.tsv")
    assert t.columns[-10:] == WCOLS + CCOLS
    placed = t.filter(pl.col("status").is_in(["included", "moved"]))
    other = t.filter(~pl.col("status").is_in(["included", "moved"]))
    assert len(placed) >= 2 and placed["coverage_fold"].null_count() == 0
    assert placed["kmer_distance_ratio"].null_count() < len(placed) and placed["gc_z"].null_count() < len(placed)
    assert sum(other[c].null_count() for c in WCOLS[:3]) == 3 * len(other)
    assert set(other["warnings"]) <= {""}
    for r in placed.iter_rows(named=True):
        want = PW.format_warnings(PW.warning_items(r["coverage_fold"], np.nan if r["gc_z"] is None else r["gc_z"],
                                                   np.nan if r["kmer_distance_ratio"] is None
                                                   else r["kmer_distance_ratio"]))
        # the file holds 4 decimals: the cell is recomputed from them, except right at a cut-off
        assert r["warnings"] == want or abs(abs(r["gc_z"] or 0) - 4) < 1e-3, r["contig"]
    res = json.loads((base_run.out / "params.json").read_text())["placement_warnings_result"]
    assert res["placements"] == len(placed) and set(res["warned"]) == {"coverage", "gc", "kmer"}
    assert "placement warnings:" in base_run.log and "nothing blocked" in base_run.log
    # the context: on flags (own bin) and inclusions (target bin) only
    ctx = t.filter(pl.col("context_bin").fill_null("") != "")
    assert set(ctx["status"]) <= {"contaminant", "moved", "included"}
    assert set(t.filter(pl.col("status").is_in(["contaminant", "moved", "included"]))["contig"]) == set(ctx["contig"])
    mv = ctx.filter(pl.col("status") == "moved")
    assert (mv["context_bin"] == mv["given_bin"]).all()
    inc = ctx.filter(pl.col("status") == "included")
    assert (inc["context_bin"] == inc["new_bin"]).all()
    assert "flag context:" in base_run.log


def _decision_files_without_warnings(run):
    """The decision files of a run, with the warning columns taken out of contig_decisions.tsv."""
    out = {}
    for f in DECISION_FILES + ["bin_evidence.tsv"]:
        if f == "contig_decisions.tsv":
            t = pl.read_csv(run.out / f, separator="\t", infer_schema_length=0)  # all text: no reformatting
            out[f] = t.drop([c for c in WCOLS + CCOLS if c in t.columns])
        else:
            out[f] = (run.out / f).read_bytes()
    return out


def test_off_is_the_table_without_the_columns_and_decisions_never_change(community, base_run, tmp_path):
    """--no-warnings: no warning columns, no params entry; the decision files equal those of the default run apart
    from the four columns. With cut-offs that warn every assessable placement, decisions are still identical."""
    out = copy_cache(base_run, tmp_path / "off")
    off = run_pipeline(**community.args(out), cache_dir=str(out / "cache"), placement_warnings=False)
    t = off.table("contig_decisions.tsv")
    assert not set(WCOLS + CCOLS) & set(t.columns) and t.columns == base_run.table("contig_decisions.tsv").columns[:-len(WCOLS + CCOLS)]
    assert "placement_warnings_result" not in json.loads((off.out / "params.json").read_text())
    assert "placement warnings" not in off.log
    out = copy_cache(base_run, tmp_path / "all")
    allw = run_pipeline(**community.args(out), cache_dir=str(out / "cache"), warn_coverage_fold=1.000001,
                        warn_gc_z=1e-9, warn_kmer_ratio=1e-9)
    d = allw.decisions
    placed = [r for r in d.values() if r["status"] in ("included", "moved")]
    assert placed and all(r["warnings"] for r in placed)
    a, b, c = (_decision_files_without_warnings(x) for x in (off, base_run, allw))
    for f in a:
        if f == "contig_decisions.tsv":
            assert a[f].equals(b[f]) and a[f].equals(c[f])
        else:
            assert a[f] == b[f] == c[f], f


def test_not_assessable_bins_leave_gc_and_kmer_empty(community, base_run, tmp_path, monkeypatch):
    real = C.composition_measures
    monkeypatch.setattr(C, "composition_measures", lambda *a, **k: real(*a, **dict(k, min_windows=10 ** 9)))
    out = copy_cache(base_run, tmp_path / "out")
    run = run_pipeline(**community.args(out), cache_dir=str(out / "cache"))
    placed = run.table("contig_decisions.tsv").filter(pl.col("status").is_in(["included", "moved"]))
    # an all-empty column reads as text
    assert all(x in (None, "") for c in ("gc_z", "kmer_distance_ratio") for x in placed[c])
    assert placed["coverage_fold"].null_count() == 0
    assert all(not w or set(PW.parse_warnings(w)) == {"coverage"} for w in placed["warnings"])
    res = json.loads((run.out / "params.json").read_text())["placement_warnings_result"]
    assert res["not_assessable"]["gc"] == res["not_assessable"]["kmer"] == len(placed)


def test_run_with_warnings_same_for_any_worker_count(community, base_run, tmp_path):
    """One generator per (contig, bin) from the run seed: 1 and 3 workers give the same files."""
    runs = []
    for w in (1, 3):
        out = copy_cache(base_run, tmp_path / f"w{w}")
        runs.append(run_pipeline(**community.args(out), cache_dir=str(out / "cache"), workers=w))
    for f in DECISION_FILES:
        assert (runs[0].out / f).read_bytes() == (runs[1].out / f).read_bytes(), f


def test_bad_cut_offs_are_input_errors(community, tmp_path):
    from epirefine.io import InputError
    with pytest.raises(InputError, match="--warn-coverage-fold"):
        run_pipeline(**community.args(tmp_path / "a"), warn_coverage_fold=1.0)
    with pytest.raises(InputError, match="--warn-max-window"):
        run_pipeline(**community.args(tmp_path / "b"), warn_max_window=500)
