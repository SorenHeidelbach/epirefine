"""Guards of the caller fit (detection.fit_detection_by_bin): each check logs a warning and changes no value."""
import numpy as np
import polars as pl
import pytest

import epirefine.detection as D


def _counts(groups: dict, seed=3, sites=300, kappa=12.0):
    """groups: group -> list of per-bin methylated levels (one entry per bin). kappa None = pure binomial sites."""
    rng = np.random.default_rng(seed)
    rows = []
    for g, levels in groups.items():
        for b, mu in enumerate(levels):
            n = rng.poisson(25, sites) + 1
            p = np.full(sites, mu) if kappa is None else rng.beta(mu * kappa, (1 - mu) * kappa)
            rows.append(pl.DataFrame({"group": g, "bin": b, "n": n, "k": rng.binomial(n, p)}))
    return pl.concat(rows).group_by("group", "bin", "n", "k").agg(pl.len().alias("w"))


def _fit(counts, modtype, names=None):
    lines = []
    det = D.fit_detection_by_bin(counts, modtype, log=lines.append, group_names=names)
    return det, lines


def _same(a, b):
    assert sorted(a) == sorted(b)
    for g in a:
        assert a[g] == b[g], g


NORMAL = {0: [0.9, 0.9, 0.02, 0.02, 0.02], 1: [0.02, 0.02, 0.85, 0.85, 0.02]}


def test_a_clean_fit_gives_no_warning_and_the_same_values_as_without_a_log():
    c = _counts(NORMAL)
    det, lines = _fit(c, {0: "a", 1: "a"})
    assert lines == []
    _same(det, D.fit_detection_by_bin(c, {0: "a", 1: "a"}))


def test_no_convergence_is_warned_with_the_group_and_the_result_is_kept(monkeypatch):
    c = _counts(NORMAL)
    ref = D.fit_detection_by_bin(c, {0: "a", 1: "a"})
    real = D.minimize

    def failing(*a, **k):
        res = real(*a, **k)
        res.success = False
        res.message = "ABNORMAL: test"
        return res

    monkeypatch.setattr(D, "minimize", failing)
    det, lines = _fit(c, {0: "a", 1: "a"}, names={0: "GATC_a-1", 1: "CCWGG_m-1"})
    _same(det, ref)   # the values are those of the fit as it is
    conv = [x for x in lines if "did not converge" in x]
    assert any("0 (GATC_a-1) unmethylated: ABNORMAL: test" in x for x in conv)
    assert any("1 (CCWGG_m-1) methylated" in x for x in conv)
    assert any("modification type a" in x for x in conv)
    assert all("best of" in x for x in conv)


def test_low_methylated_mean_is_warned():
    c = _counts({0: [0.55, 0.55, 0.55, 0.01, 0.01], 1: NORMAL[1]})
    det, lines = _fit(c, {0: "a", 1: "a"})
    assert det[0].mu1 < D.MU1_LOW
    low = [x for x in lines if "below 0.6" in x and "groups" in x]
    assert len(low) == 1 and "0 (" in low[0] and "1 (" not in low[0]


def test_concentration_at_its_bound_is_warned():
    # sites read all-or-nothing (97% with no modified read, 3% with all reads modified): the unpenalised mod-type
    # fit ends at the lower bound of the concentration
    c = pl.DataFrame({"group": [0] * 10, "bin": [b for b in range(5) for _ in (0, 1)], "n": [20] * 10,
                      "k": [0, 20] * 5, "w": [194, 6] * 5})
    det, lines = _fit(c, {0: "a"})
    assert any(x.endswith("the unmethylated concentration of modification type a is at its bound") for x in lines)
    assert det[0].kappa0 < 1


def test_single_labelled_methylated_bin_is_warned():
    c = _counts({0: [0.9, 0.02, 0.02, 0.02], 1: [0.9, 0.9, 0.02, 0.02]})
    _, lines = _fit(c, {0: "a", 1: "a"})
    single = [x for x in lines if "single labelled bin" in x]
    assert len(single) == 1 and single[0].endswith("groups: 0")


def test_note_reports_bounds_and_convergence():
    class R:
        success, message = False, "x"
    info = {}
    D._note(info, R(), np.log(1e4))
    assert info == {"converged": False, "message": "x", "kappa_at_bound": True}
    D._note(info, R(), np.log(0.3 * 1.005))
    assert info["kappa_at_bound"] is True
    D._note(info, R(), np.log(1e4 / 1.02))
    assert info["kappa_at_bound"] is False
    D._note(None, R(), 0.0)   # no info asked for: nothing to do


def test_detection_table_reports_omega_and_methylated_bins():
    c = _counts({0: [0.9, 0.9, 0.9, 0.02, 0.02], 1: [0.02] * 5})
    det, _ = _fit(c, {0: "a", 1: "a"})
    t = D.detection_table(det)
    assert t.columns[-2:] == ["omega", "meth_bins"]
    r = {row["group"]: row for row in t.iter_rows(named=True)}
    assert 0.9 < r[0]["omega"] <= 1 and r[0]["meth_bins"] == 3
    assert np.isnan(r[1]["omega"]) and r[1]["meth_bins"] == 0   # no methylated bin: the type's component
