"""The reverse direction of the expected evidence (assignability.margin_unknown_vs_bin) on threads: the same bits as
the one-thread loop it replaced, for any number of threads."""
import numpy as np
import pytest


def _one_thread(model, H1, H0, bins, temperature, states, batch=256):
    """margin_unknown_vs_bin as of 0.13.0 as first built (every step on the calling thread). With the log-sum it used,
    scipy's: epirefine.model.logsumexp has the bits of scipy 1.15 and later only, and before 1.15 scipy summed in
    another order (last-bit differences under the lowest allowed scipy, 1.11)."""
    from scipy.special import logsumexp

    from epirefine.assignability import asimov
    l_off, l_on, c = states
    c = np.asarray(c, np.float64)
    unk = np.logaddexp(np.log1p(-c)[:, None] + l_off, np.log(c)[:, None] + l_on)
    x = model.grid.x
    phis = [(np.exp(l_off) * x).sum(-1), (np.exp(l_on) * x).sum(-1)]
    out = np.zeros(len(bins))
    for s in range(0, len(bins), batch):
        sl = slice(s, s + batch)
        n = len(bins[sl])
        prof = model.log_prof[bins[sl]]
        tot = np.zeros(n)
        for w, phi in ((1 - c, phis[0]), (c, phis[1])):
            Lp = model.marginal(asimov(H1[sl], H0[sl], np.broadcast_to(phi, (n, len(phi)))))
            Lp = np.asarray(Lp, np.float64)
            du = logsumexp(Lp + unk[None], axis=-1) - logsumexp(Lp + prof, axis=-1)
            tot += (w[None, :] * du).sum(1)
        out[sl] = tot / temperature
    return out


@pytest.mark.parametrize("tau", [np.inf, 30.0])
def test_reverse_evidence_on_threads_is_the_one_thread_result(monkeypatch, tau):
    import epirefine.model as M
    from epirefine.assignability import margin_unknown_vs_bin
    from epirefine.grid import Grid
    rng = np.random.default_rng(8)
    Mg, G, H, U = 20, 64, 5, 700  # 700 units: two full batches of 256 and a short one

    def tables(n):
        L = -rng.gamma(2.0, 40.0, (n, Mg, G))
        L[rng.random((n, Mg)) < 0.2] = 0.0
        return L.astype(np.float32)
    L, cb = tables(200), rng.integers(0, H, 200)
    m = M.FittedModel(L, cb, H, ["a"] * Mg, Grid(G), tau)
    H1 = rng.normal(-3, 1, (U, Mg, G)).astype(np.float32)
    H0 = rng.normal(-3, 1, (U, Mg, G)).astype(np.float32)
    bins = rng.integers(0, H, U)
    l_off, l_on, _ = m.state_split()
    c = rng.uniform(0.01, 0.6, Mg)
    ref = _one_thread(m, H1, H0, bins, 2.5, (l_off, l_on, c))
    for threads in (1, 3, 8):
        monkeypatch.setattr(M, "_n_threads", lambda: threads)
        got = margin_unknown_vs_bin(m, H1, H0, bins, 2.5, (l_off, l_on, c))
        assert np.array_equal(got, ref), threads
