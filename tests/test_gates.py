"""The two contig gates (0.13; user ruling of 2026-11-26: calls only for contigs of at least 5 kb and 10x).

The call gate (--min-contig-coverage 10, --min-contig-length 5000) decides which contigs may get a call. The estimate
gate (--estimate-min-coverage, --estimate-min-length; by default the single gate of 0.12, 5x and 1 kb) decides which
contigs the model learns from. Raising the call gate must remove calls only: the estimates stay those of 0.12.
"""
import json

import numpy as np
import polars as pl

from helpers import copy_cache, run_pipeline


def test_cli_defaults_are_10x_and_5kb():
    from epirefine.cli import build_parser
    a = build_parser().parse_args(["run", "--assembly", "a", "--pileup", "p", "--contig-bin", "c", "--motifs", "m",
                                   "--out", "o"])
    assert a.min_contig_coverage == 10.0 and a.min_contig_length == 5000
    assert a.estimate_min_coverage is None and a.estimate_min_length is None


def test_estimate_gate_defaults_to_the_gate_of_012_or_the_call_gate_if_lower():
    from epirefine.pipeline import estimate_gates
    assert estimate_gates(10.0, 5000) == (5.0, 1000)
    assert estimate_gates(5.0, 1000) == (5.0, 1000)     # the gates of 0.12 given explicitly: one gate, as before
    assert estimate_gates(2.0, 500) == (2.0, 500)       # a lower call gate also lowers the estimate gate
    assert estimate_gates(0.0, 0) == (0.0, 0)           # "0 decides all" still learns from all
    assert estimate_gates(10.0, 5000, 8.0, 2000) == (8.0, 2000)


def test_call_mask_removes_calls_but_not_estimates():
    from epirefine.refine import refine
    S = np.array([[0., -50, -50], [-50, 0., -50], [0., -50, -50], [-50, -50, 0.], [-50, -50, 0.], [-50, 0., -50]])
    given = np.array([0, 0, 0, -1, -1, -1])
    Su = np.full(6, -40.0)
    can_call = np.array([True, False, True, True, False, True])  # contig 1 (foreign to bin 0) and 4 (fits bin 2)
    a = refine(S, Su, given, given >= 0, temperature=1.0)
    b = refine(S, Su, given, given >= 0, temperature=1.0, can_call=can_call)
    assert a.contaminant[1] and a.include_bin[4] == 2                  # without the call gate: flagged, included
    assert not b.contaminant[1] and b.include_bin[4] == -1             # with it: no call
    assert b.p_unknown == a.p_unknown and b.eps == a.eps                # the estimates did not change
    assert np.isnan(b.p_foreign[1]) and not np.isnan(a.p_foreign[1])    # no P(foreign) without a call
    keep = can_call
    assert (b.contaminant[keep] == a.contaminant[keep]).all() and (b.include_bin[keep] == a.include_bin[keep]).all()
    assert not b.candidate[1] and not b.candidate[4]


def _params(run):
    return json.loads((run.out / "params.json").read_text())


def test_raising_the_call_gate_changes_calls_only(community, base_run, tmp_path):
    """The default run (calls from 10x and 5 kb) against the same community with the gates of 0.12 (5x, 1 kb): every
    estimate is identical, contigs inside the call gate get the same call, the others get no call."""
    out = copy_cache(base_run, tmp_path / "old")
    old = run_pipeline(**community.args(out), cache_dir=str(out / "cache"), min_contig_coverage=5.0,
                       min_contig_length=1000)
    pn, po = _params(base_run), _params(old)
    for k in ("p_unknown", "contamination_rate", "temperature", "tau", "fitted_temperature", "unknown_eta",
              "unknown_lam", "n_fragments"):
        assert pn[k] == po[k], k
    assert pn["estimate_gate_used"] == po["estimate_gate_used"] == [5.0, 1000]
    assert (base_run.out / "unbinned_prior.tsv").read_bytes() == (old.out / "unbinned_prior.tsv").read_bytes()
    for f in ("calibration/summary.tsv", "calibration/fragments.tsv"):
        assert (base_run.out / f).read_bytes() == (old.out / f).read_bytes(), f
    cols = ["contig", "length", "coverage", "status", "new_bin"]
    new = pl.read_csv(base_run.out / "contig_decisions.tsv", separator="\t").select(cols)
    ref = pl.read_csv(old.out / "contig_decisions.tsv", separator="\t").select(cols)
    t = new.join(ref, on="contig", suffix="_old")
    inside = (pl.col("coverage") >= 10) & (pl.col("length") >= 5000)
    same = t.filter(inside)
    assert same.height > 0 and (same["status"] == same["status_old"]).all() and (same["new_bin"] == same["new_bin_old"]).all()
    outside = t.filter(~inside)
    assert outside.height > 0
    assert outside["status"].is_in(["low_coverage", "too_short"]).all()
    # no call: a binned contig stays in its bin, an unbinned contig stays unbinned
    assert outside.filter(pl.col("status") == "too_short").height >= 6
