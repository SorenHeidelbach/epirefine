"""The compiled pileup reader (epirefine._kernels): used when the install has it and the run has the site
definition it implements, switched off by EPIREFINE_RS=0, and never needed. The comparison tests are skipped
when the install has no compiled extension (pure wheel); the fallback tests always run."""
import sys

import polars as pl
import pytest

from epirefine import _rs as R
from epirefine import sites
from helpers import assert_same_outputs_to_rounding, run_pipeline

HAVE_RS = R.load()[0] is not None
needs_rs = pytest.mark.skipif(not HAVE_RS, reason="no compiled kernels in this install")
LEGACY = {"group_rank": None, "pairing": "sequence", "strand_sites": "sum", "motifs": [("GATC", 1, "a")]}


def test_switched_off_by_the_environment(monkeypatch):
    for off in ("0", "false", "no", "off", " OFF "):
        monkeypatch.setenv("EPIREFINE_RS", off)
        assert sites._rs() is None and sites._rs(LEGACY) is None


def test_absent_package_means_the_python_pass(monkeypatch):
    monkeypatch.delenv("EPIREFINE_RS", raising=False)
    monkeypatch.setitem(sys.modules, "epirefine._kernels", None)  # import -> ImportError, as in the pure wheel
    assert sites._rs() is None and sites._rs(LEGACY) is None


@needs_rs
def test_used_only_for_the_site_definition_it_implements(monkeypatch):
    monkeypatch.delenv("EPIREFINE_RS", raising=False)
    assert sites._rs() is not None and sites._rs(LEGACY) is not None and sites._rs({"motifs": [("GATC", 1, "a")]}) is not None
    # every strand rule (0.12.1 on: groups, auto and split as well as sum)
    for rule in ("groups", "auto", "split"):
        assert sites._rs({**LEGACY, "strand_sites": rule}) is not None
    # a pairing rule counts as implemented when it pairs the motif list as "sequence" does
    plain = [("GATC", 1, "a"), ("GGATG", 2, "a"), ("CATCC", 1, "a")]
    two_positions = plain + [("GAANNNNNNTGC", 1, "a"), ("GAANNNNNNTGC", 2, "a"), ("GCANNNNNNTTC", 1, "a")]
    assert sites._rs({**LEGACY, "pairing": "position", "motifs": plain}) is not None
    assert sites._rs({**LEGACY, "pairing": "position", "motifs": two_positions}) is None
    assert sites._rs({**LEGACY, "pairing": "separate", "motifs": plain}) is None
    assert sites._rs({**LEGACY, "group_rank": [1, 2]}) is None


@needs_rs
def test_a_build_without_the_strand_rules_reads_them_with_the_python_pass(monkeypatch):
    """A build from before the strand rules (no feature pileup_reader_strand_sites) still reads sum; the other rules
    fall back to the Python pass instead of failing."""
    monkeypatch.delenv("EPIREFINE_RS", raising=False)
    rs = sites._rs(LEGACY)
    real = rs.supports
    monkeypatch.setattr(rs, "supports", lambda f: f != "pileup_reader_strand_sites" and real(f))
    assert sites._rs(LEGACY) is not None
    for rule in ("groups", "auto", "split"):
        assert sites._rs({**LEGACY, "strand_sites": rule}) is None


def _site_rows(run) -> pl.DataFrame:
    parts = sorted((run.out / "cache" / "sites").glob("*.parquet"))
    return pl.concat([pl.read_parquet(p) for p in parts]).sort("contig", "group", "pos")


@needs_rs
@pytest.mark.parametrize("strand_sites", ["sum", "groups"])
def test_kernel_and_python_pass_give_the_same_sites_and_outputs(community, tmp_path, monkeypatch, many_ranges,
                                                                  strand_sites):
    """Same site rows (values and types; the part files byte for byte) and the same output files, on a pileup read
    in several ranges, for the old rule (sum) and the default (groups). The switch also turns the compiled model
    kernels off and on, when the package has them: the tables are then equal as written and the full-precision
    numbers of params.json to rounding (tests/test_rs_model.py)."""
    kernel_sites = dict(shared_sites="sample", strand_sites=strand_sites)  # what it implements (default pairing)
    monkeypatch.setenv("EPIREFINE_RS", "0")
    py = run_pipeline(**community.args(tmp_path / "py"), workers=2, **kernel_sites)
    monkeypatch.setenv("EPIREFINE_RS", "1")
    rs = run_pipeline(**community.args(tmp_path / "rs"), workers=2, **kernel_sites)
    assert "(compiled reader)" in rs.log and "(compiled reader)" not in py.log
    a, b = _site_rows(py), _site_rows(rs)
    assert a.schema == b.schema and a.equals(b)
    assert ("half" in a.columns) == (strand_sites == "groups")
    pa, pb = (sorted((r.out / "cache" / "sites").glob("*.parquet")) for r in (py, rs))
    assert len(pa) > 1 and [p.name for p in pa] == [p.name for p in pb]
    assert all(x.read_bytes() == y.read_bytes() for x, y in zip(pa, pb))
    assert_same_outputs_to_rounding(py.out, rs.out)
