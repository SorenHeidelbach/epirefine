"""Scoring in batches under the unbinned prior (FittedModel.score with state_terms=True): the same bits as scoring
all units at once, for any batch size, with and without the compiled kernels, and the same output files."""
import functools

import numpy as np
import pytest

from helpers import copy_cache, differing_files, run_pipeline


def _model_and_table(rng, U, Mg=12, G=64, H=6):
    import epirefine.model as M
    from epirefine.grid import Grid

    def tables(n):
        L = -rng.gamma(2.0, 40.0, (n, Mg, G))
        L[rng.random((n, Mg)) < 0.2] = 0.0
        return L.astype(np.float32)
    L, cb = tables(300), rng.integers(0, H, 300)
    m = M.FittedModel(L, cb, H, ["a"] * Mg, Grid(G), 100.0)
    m.set_unknown_params(0.05, 0.9)
    return m, tables(U)


@pytest.mark.parametrize("kernels", [True, False])
def test_spilled_scores_are_the_scores_of_all_units_at_once(tmp_path, monkeypatch, kernels):
    """score(lp_rows, state_terms=True, spill_dir) in batches of 2,048 and 4,096 units (last batch short) returns the
    S, Su, Au, Su_comm, R, the kept Lp rows and the state terms that score() of all units at once and state_terms()
    return, bit for bit. The community terms Au come from BLAS products over all units: a batch's own product
    differs in the last bits where BLAS splits it over its threads (so the batches read them from the file)."""
    import epirefine.model as M
    if kernels:
        if M._rs("score_sums") is None:
            pytest.skip("epirefine-rs without score_sums")
    else:
        monkeypatch.setenv("EPIREFINE_RS", "0")
        monkeypatch.setattr(M, "ROWS_MIN", 1)  # without the kernel only the row form is scored in batches
    rng = np.random.default_rng(11)
    # 16,700 units x 4 groups: on a 4-core machine a batch's own community product (the 0.12 batched path) differed
    # from the product over all units in 8 cells
    U = 8 * 2048 + 316
    m, Lt = _model_and_table(rng, U, Mg=4)
    rows = np.sort(rng.choice(U, 900, replace=False))
    ref = m.score(Lt)                                    # all units at once, every Lp row kept (the old path)
    off, on, _ = m.state_terms(ref)
    spilled = []
    real = M.FittedModel._score_spilled
    monkeypatch.setattr(M.FittedModel, "_score_spilled", lambda self, *a: (spilled.append(1), real(self, *a))[1])
    for batch in (2048, 4096):
        monkeypatch.setattr(M.FittedModel, "SCORE_BATCH", batch)
        got = m.score(Lt, lp_rows=rows, state_terms=True, spill_dir=tmp_path)
        for f in ("S", "Su", "Au", "Su_comm", "R"):
            assert np.array_equal(getattr(ref, f), getattr(got, f)), (batch, f)
        assert np.array_equal(ref.Lp[rows], got.Lp) and np.array_equal(got.lp_rows, rows)
        assert np.array_equal(off, got.off) and np.array_equal(on, got.on)
        assert all(x is y for x, y in zip(m.state_terms(got)[:2], (got.off, got.on)))
    assert spilled == [1, 1]
    assert not list(tmp_path.iterdir())  # the temporary file is gone


def test_spill_falls_back_to_all_units_at_once(tmp_path, monkeypatch):
    """When the temporary file cannot be written (here: no space), the units are scored all at once: the same bits."""
    import epirefine.model as M
    if M._rs("score_sums") is None:
        pytest.skip("epirefine-rs without score_sums")
    rng = np.random.default_rng(5)
    U = 2048 + 300
    m, Lt = _model_and_table(rng, U)
    rows = np.arange(0, U, 7)
    monkeypatch.setattr(M.FittedModel, "SCORE_BATCH", 2048)
    ref = m.score(Lt, lp_rows=rows, state_terms=True, spill_dir=tmp_path)

    def no_space(fd, buf, off):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(M.os, "pwrite", no_space)
    got = m.score(Lt, lp_rows=rows, state_terms=True, spill_dir=tmp_path)
    for f in ("S", "Su", "Au", "Su_comm", "R", "Lp", "off", "on"):
        assert np.array_equal(getattr(ref, f), getattr(got, f)), f


@pytest.mark.parametrize("batches", [(16, 32), (48,)])
def test_unbinned_prior_outputs_for_any_score_batch(community, base_run, tmp_path, monkeypatch, batches):
    """Every output file of the default run (unbinned prior) is the same when the contigs are scored in batches of
    16, 32 or 48 units as when they are scored all at once by the old path (no spill folder), with one worker and
    with three. The synthetic community has 56 contigs x 12 groups: the limits that keep small tables in one piece
    are forced down in every run here, the reference included (marginalize_unit's batch and the row form's slice
    to 8 units, the row form for every table, the community product from 1 cell)."""
    import epirefine.model as M
    real_marg = M.marginalize_unit
    monkeypatch.setattr(M, "marginalize_unit", functools.partial(real_marg, batch=8))
    monkeypatch.setattr(M, "MARGINAL_BATCH", 8)
    monkeypatch.setattr(M, "ROWS_STEP", 8)
    monkeypatch.setattr(M, "COMMUNITY_PRODUCT_MIN", 1)
    monkeypatch.setattr(M, "_score_form", lambda U, H, Mg: "rows")  # batching needs the row form or the kernel
    spilled = []
    real = M.FittedModel._score_spilled
    monkeypatch.setattr(M.FittedModel, "_score_spilled", lambda self, *a: (spilled.append(1), real(self, *a))[1])
    ref = run_pipeline(**community.args(copy_cache(base_run, tmp_path / "ref")), tables_in_memory=True)
    assert "unbinned-genome prior" in ref.log and not spilled
    for k, batch in enumerate(batches):
        monkeypatch.setattr(M.FittedModel, "SCORE_BATCH", batch)
        run = run_pipeline(**community.args(copy_cache(base_run, tmp_path / f"b{batch}")), workers=1 + 2 * (k % 2))
        assert len(spilled) == k + 1, "the batched path did not run"
        assert differing_files(ref.out, run.out) == []
