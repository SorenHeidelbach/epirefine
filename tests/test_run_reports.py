"""Per-run reports that change no decision (2026-11-27, items 4 and 8): calibration where calls are made
(calibrate.calibration_check) and the context of flags and inclusions (placement_warnings.flag_context)."""
import numpy as np
import polars as pl

from epirefine.calibrate import FragmentFit, calibration_check
from epirefine.placement_warnings import flag_context


def _ff(S, fbin, Su, length, distinct=None):
    n = len(fbin)
    return FragmentFit(S=np.asarray(S, float), fbin=np.asarray(fbin), Su_comm=np.asarray(Su, float), R={},
                       kept=np.ones(n, bool), distinct=np.ones(n, bool) if distinct is None else np.asarray(distinct),
                       length=np.asarray(length), n_sites=np.full(n, 100.0), difference=np.zeros(n))


def test_calibration_check_counts_errors_in_the_band():
    # 3 bins; pieces of bin 0 that bin 1 wins at about P 0.95 (errors), pieces of bin 2 that it wins at P ~0.95
    S = [[0, np.log(19 * 1), -50], [0, np.log(19), -50], [-50, -50, 0], [-50, -50, 0]]
    S = np.array(S, float)
    S[2:, 2] = 0.0
    Su = np.array([-60, -60, -3.5, -3.5])
    ff = _ff(S, [0, 0, 2, 2], Su, [2000, 5000, 2000, 5000])
    rows = {(r["test"], r["length"]): r for r in calibration_check(ff, 1.0, None, 1.0, 1e-6, ["a", "b", "c"], n_boot=50)}
    a = rows[("A", "all")]
    # bin 2's pieces are right at P ~1 (above the band): only bin 0's two errors are in it
    assert a["pieces"] == 2 and a["observed_errors"] == 2
    assert np.isclose(a["expected_errors"], 2 * 0.05, atol=0.01)
    assert a["top_source_bins"] == "a:2" and a["top_wrong_winners"] == "b:2"
    assert rows[("A", "2000")]["pieces"] == 1
    assert {"B", "B_all"} <= {t for t, _ in rows}


def test_unknown_shares_replace_the_unknown_score():
    rng = np.random.default_rng(1)
    off, on = rng.normal(-5, 1, (6, 4)), rng.normal(-5, 1, (6, 4))
    ff = _ff(rng.normal(size=(6, 3)), [0, 1, 2, 0, 1, 2], np.zeros(6), [2000] * 6)
    ff.state_off, ff.state_on = off, on
    c = np.array([0.1, 0.5, 0.9, 0.3])
    g = ff.with_unknown_shares(c)
    want = np.logaddexp(np.log1p(-c) + off, np.log(c) + on).sum(1)
    np.testing.assert_allclose(g.Su_comm, want)
    assert ff.Su_comm.sum() == 0 and g.S is ff.S


def test_flag_context_leaves_the_contig_out_of_its_bin():
    # bin 0: contigs 0 (flagged, 10 kb, 5x, GC 0.7) and 1 (90 kb, 50x, GC 0.5); contig 2 included into bin 0
    cov = np.array([5.0, 50.0, 100.0])
    L = np.array([10_000, 90_000, 20_000])
    gc = np.array([0.7, 0.5, 0.45])
    given = np.array([0, 0, -1])
    ref_bin = np.array([0, -1, 0])
    meth = np.array([[True, True, True, False]])
    ns = np.array([[10, 10, 0, 5], [10, 10, 10, 10], [3, 0, 0, 0]])
    phi = np.array([[0.05, 0.9, 0.5, 0.5], [0.9, 0.9, 0.9, 0.1], [0.95, 0.5, 0.5, 0.5]])
    out = flag_context(np.array([0, 2]), ref_bin, cov, L, gc, given, 1, meth, ns, phi)
    assert np.isclose(out["coverage_ratio"][0], 5 / 50) and np.isclose(out["gc_difference"][0], 20.0)
    # the included contig against the whole bin
    assert np.isclose(out["coverage_ratio"][2], 100 / ((5 * 10 + 50 * 90) / 100))
    assert (out["host_motifs_methylated"][0], out["host_motifs_unmethylated"][0], out["host_motifs_no_sites"][0]) == (1, 1, 1)
    assert (out["host_motifs_methylated"][2], out["host_motifs_unmethylated"][2], out["host_motifs_no_sites"][2]) == (1, 0, 2)
    assert np.isnan(out["coverage_ratio"][1]) and out["host_motifs_methylated"][1] == -1

