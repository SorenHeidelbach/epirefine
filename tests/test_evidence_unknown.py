"""Expected evidence against the unknown the posteriors use (contig-model review, 2026-11-27, item 3).

With --unknown-prior unbinned the posteriors score an unbinned genome with the unbinned contigs' state frequencies,
not the bins' community draw (model.log_pi). E is now measured against that hypothesis (FittedModel.unbinned_profile),
and an unbinned contig is called `no_methylation_evidence` only when the bin cannot be told from the unknown in
either direction.
"""
import numpy as np
from scipy.special import logsumexp

import epirefine.assignability as A
import epirefine.model as M
from epirefine.grid import Grid
from epirefine.refine import Refinement, write_outputs


def _model(rng, H=5, Mg=7):
    grid = Grid(64)
    model = object.__new__(M.FittedModel)
    lp = np.log(rng.dirichlet(np.ones(64) * 0.3, (H, Mg)))
    model.grid, model.n_bins, model.log_prof = grid, H, lp
    model.log_pi = np.log(np.exp(lp).mean(0))
    model.T = M.transition_spec(grid, float("inf"))
    return model


def test_unbinned_profile_scores_as_the_state_mixture():
    """Scoring against unbinned_profile(c) is sum over groups of log((1 - c) e^off + c e^on), the unknown's score."""
    rng = np.random.default_rng(3)
    model = _model(rng)
    Lp = np.log(rng.dirichlet(np.ones(64), (40, 7)))
    up = model.grid.x[None, :] >= 0.5
    q = np.exp(logsumexp(np.where(up, model.log_pi, -np.inf), axis=-1))
    l_on = np.where(up, model.log_pi, -np.inf) - np.log(q)[:, None]
    l_off = np.where(~up, model.log_pi, -np.inf) - np.log1p(-q)[:, None]
    off, on = logsumexp(Lp + l_off[None], -1), logsumexp(Lp + l_on[None], -1)
    c = rng.uniform(0.05, 0.6, 7)
    want = np.logaddexp(np.log1p(-c)[None] + off, np.log(c)[None] + on).sum(1)
    got = A.score_units(Lp, model.unbinned_profile(c)[None])[:, 0]
    np.testing.assert_allclose(got, want, rtol=1e-10)
    # at the bins' own frequencies it is the community draw
    np.testing.assert_allclose(A.score_units(Lp, model.unbinned_profile(q)[None])[:, 0],
                               A.score_units(Lp, model.log_pi[None])[:, 0], rtol=1e-10)


def test_margin_against_another_unknown_and_the_reverse_direction():
    rng = np.random.default_rng(4)
    model = _model(rng)
    U = 50
    H1, H0 = (-rng.gamma(2.0, 3.0, (U, 7, 64)) for _ in range(2))
    t = rng.integers(0, model.n_bins, U)
    base = A.margin_vs_unknown(model, H1, H0, t, 2.0)
    np.testing.assert_allclose(A.margin_vs_unknown(model, H1, H0, t, 2.0, unknown_prof=model.log_pi), base)
    other = model.unbinned_profile(np.full(7, 0.02))
    assert not np.allclose(A.margin_vs_unknown(model, H1, H0, t, 2.0, unknown_prof=other), base)
    l_off, l_on, _ = model.state_split()
    c = np.full(7, 0.02)
    rev = A.margin_unknown_vs_bin(model, H1, H0, t, 2.0, (l_off, l_on, c))
    assert rev.shape == (U,) and np.isfinite(rev).all()
    # the expectation over the unknown's states is the weighted sum of one pass per state (c = 0 / 1: one state)
    r0 = A.margin_unknown_vs_bin(model, H1, H0, t, 2.0, (l_off, l_on, np.full(7, 1e-12)))
    r1 = A.margin_unknown_vs_bin(model, H1, H0, t, 2.0, (l_off, l_on, np.full(7, 1 - 1e-12)))
    assert np.isfinite(r0).all() and np.isfinite(r1).all()


def test_unbinned_contig_needs_both_directions_low(tmp_path):
    """E of the best bin over the unknown below 3 but the reverse above 3: the sites can tell the two apart, so the
    contig is `unbinned`, not `no_methylation_evidence` (before 2026-11-27 only the first direction was read)."""
    n = 3
    ref = Refinement(p_unknown=0.5, eps=0.05, p_foreign=np.full(n, np.nan), best_alt=np.array([2, 2, 2]),
                     p_best_alt=np.full(n, 0.95), contaminant=np.zeros(n, bool), candidate=np.zeros(n, bool),
                     include_bin=np.full(n, -1))
    P = np.tile([[0.04, 0.01, 0.95]], (n, 1))
    lengths = {f"c{i}": 10_000 for i in range(n)}
    write_outputs(tmp_path, list(lengths), lengths, np.array([-1, -1, -1]), ["b0", "b1"], ref, np.full(n, 100), set(),
                  P, evidence=np.array([1.0, 1.0, 5.0]), evidence_reverse=np.array([1.0, 6.0, np.nan]))
    import polars as pl
    t = pl.read_csv(tmp_path / "contig_decisions.tsv", separator="\t")
    assert t["status"].to_list() == ["no_methylation_evidence", "unbinned", "unbinned"]
    assert t["expected_evidence_reverse"][1] == 6.0


def test_reverse_evidence_values_are_the_expectation_over_the_unknowns_states():
    """The reverse direction's values, not only their finiteness (release review 2026-11-28).

    A genome without a bin is unmethylated (level x_off) in a group with weight 1 - c and methylated (x_on) with
    weight c. A bin sits at the unknown's mean level (1 - c) x_off + c x_on. Sites drawn from the unknown genome
    sit at x_off or x_on, never at the mean, so they tell the unknown from that bin clearly: the reverse evidence
    must be large and positive. With point-mass profiles and n error-free reads per group every term has a closed
    form: Lp[g] = n (phi log x_g + (1 - phi) log(1 - x_g)) at the true level phi, and per group the log BF of the
    unknown over the bin is logaddexp(log(1 - c) + Lp[g_off], log c + Lp[g_on]) - Lp[g_b], averaged over the two
    states with weights 1 - c and c. The first version (73551db) took one Asimov table at the mean level, where
    the bin explains the sites best: its value is negative here, and this test fails on it."""
    grid = Grid(64)
    x = grid.x
    model = object.__new__(M.FittedModel)
    model.grid, model.n_bins = grid, 1
    model.T = M.transition_spec(grid, float("inf"))
    Mg, n, tiny = 3, 40.0, 1e-300
    g_off, g_on = int(np.argmin(np.abs(x - 0.05))), int(np.argmin(np.abs(x - 0.9)))
    c = np.array([0.5, 0.3, 0.7])

    def point(g):
        p = np.full(len(x), tiny)
        p[g] = 1.0
        return np.log(p / p.sum())

    l_off = np.tile(point(g_off), (Mg, 1))
    l_on = np.tile(point(g_on), (Mg, 1))
    g_b = [int(np.argmin(np.abs(x - ((1 - cm) * x[g_off] + cm * x[g_on])))) for cm in c]
    model.log_prof = np.stack([point(g) for g in g_b])[None]                          # [1, M, G]
    H1 = np.tile(n * np.log(x), (1, Mg, 1))                                            # [U=1, M, G]
    H0 = np.tile(n * np.log1p(-x), (1, Mg, 1))
    temperature = 2.0
    got = A.margin_unknown_vs_bin(model, H1, H0, np.array([0]), temperature, (l_off, l_on, c))[0]

    def lp(phi, g):
        return n * (phi * np.log(x[g]) + (1 - phi) * np.log1p(-x[g]))

    want = 0.0
    for m, cm in enumerate(c):
        for w, phi in ((1 - cm, x[g_off]), (cm, x[g_on])):
            du = np.logaddexp(np.log1p(-cm) + lp(phi, g_off), np.log(cm) + lp(phi, g_on)) - lp(phi, g_b[m])
            want += w * du
    want /= temperature
    np.testing.assert_allclose(got, want, rtol=1e-9)
    assert want > 10 * Mg / temperature
    # the first version's value: one Asimov table at the unknown's mean level, where the bin fits best
    old = 0.0
    for m, cm in enumerate(c):
        phi = (1 - cm) * x[g_off] + cm * x[g_on]
        old += np.logaddexp(np.log1p(-cm) + lp(phi, g_off), np.log(cm) + lp(phi, g_on)) - lp(phi, g_b[m])
    assert old / temperature < 0 < got
