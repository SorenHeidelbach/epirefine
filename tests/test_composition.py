"""The tetranucleotide composition check on placements (--kmer-check, composition.py)."""
from __future__ import annotations

import json

import numpy as np
import pytest

from epirefine import composition as C
from helpers import copy_cache, run_pipeline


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
    ix = [C.tetra_index(seq[a:a + contig_len]) for a in range(0, len(seq), contig_len)]
    ix = [x for x in ix if len(x)]
    total = np.sum([np.bincount(x, minlength=C.N_CANON + 1)[:C.N_CANON] for x in ix], axis=0)
    return ix, total


def test_canonical_index_merges_reverse_complements():
    rng = np.random.default_rng(0)
    s = rng.integers(0, 4, 5000).astype(np.uint8)
    rc = (3 - s)[::-1].copy()
    a, b = C.tetra_index(s), C.tetra_index(rc)
    assert len(np.unique(C._CANON)) == C.N_CANON == 136
    assert np.array_equal(np.bincount(a, minlength=137), np.bincount(b, minlength=137))
    s[100] = 4  # an N removes the four 4-mers that hold it
    assert (C.tetra_index(s) == C.N_CANON).sum() == 4


def test_single_contig_bin_gives_windows_along_its_contig():
    rng = np.random.default_rng(1)
    contig = rng.integers(0, 4, 2_000_000).astype(np.uint8)  # holds 22 disjoint windows of 90 kb
    ix, total = _bin(contig, len(contig))
    piece = rng.integers(0, 4, 10_000).astype(np.uint8)
    r = C.check_one(C.tetra_index(piece), 10_000, ix, total, np.random.default_rng(2))
    assert r["status"] in (C.PASSED, C.BLOCKED) and r["windows"] == 200 and r["window_length"] == 10_000
    # below twice the cap: the whole contig against bin windows of its own length (up to 2 x 50 kb)
    r = C.check_one(C.tetra_index(rng.integers(0, 4, 90_000).astype(np.uint8)), 90_000, ix, total,
                    np.random.default_rng(2))
    assert (r["window_length"], r["contig_windows"]) == (90_000, 1)
    # from twice the cap: windows of the cap from both
    r = C.check_one(C.tetra_index(rng.integers(0, 4, 100_000).astype(np.uint8)), 100_000, ix, total,
                    np.random.default_rng(2))
    assert (r["window_length"], r["contig_windows"], r["windows"]) == (50_000, 2, 200)
    assert r["ratio"] == pytest.approx(r["distance"] / r["threshold"])


def test_bin_too_small_is_not_assessable():
    """No shortened windows: a bin that cannot hold 20 disjoint windows of the length used is not assessable."""
    rng = np.random.default_rng(1)
    ix, total = _bin(rng.integers(0, 4, 95_000).astype(np.uint8), 95_000)  # 19 windows of 5 kb
    r = C.check_one(C.tetra_index(rng.integers(0, 4, 5000).astype(np.uint8)), 5000, ix, total, np.random.default_rng(0))
    assert r["status"] == C.NOT_ASSESSABLE and r["windows"] == 0 and np.isnan(r["percentile"]) and np.isnan(r["ratio"])
    assert C.window_length(5000, np.array([95_000])) == 0
    assert C.window_length(5000, np.array([100_000])) == 5000
    assert C.window_length(5000, np.array([50_000, 49_999])) == 0           # 10 + 9
    assert C.window_length(120_000, np.array([1_000_000])) == 50_000       # 20 windows of the cap
    assert C.window_length(90_000, np.array([1_000_000])) == 0             # 11 windows of 90 kb


def test_margin_blocks_only_serious_outliers(genomes):
    """The margin scales the threshold: a check blocked at margin 1 with ratio r passes at any margin >= r; the
    100th percentile is the maximum of the bin's windows."""
    own, foreign = genomes
    ix, total = _bin(own[:1_200_000], 60_000)
    f = foreign[:20_000]
    r1 = C.check_one(C.tetra_index(f), 20_000, ix, total, np.random.default_rng(4), percentile=99, margin=1)
    rr = C.check_one(C.tetra_index(f), 20_000, ix, total, np.random.default_rng(4), percentile=99, margin=r1["ratio"])
    assert r1["status"] == C.BLOCKED and rr["status"] == C.PASSED and rr["ratio"] == r1["ratio"]
    m = C.check_one(C.tetra_index(f), 20_000, ix, total, np.random.default_rng(4), percentile=100, margin=1)
    assert m["threshold"] >= r1["threshold"] and m["percentile"] == r1["percentile"]


def test_foreign_is_blocked_and_own_pieces_about_one_percent(genomes):
    """Pieces held out of the bin's own genome are blocked in about 1% of checks (by construction: the reference
    windows are pieces of the same genome); pieces of a genome with other 4-mer preferences are blocked."""
    own, foreign = genomes
    bin_seq = own[:1_200_000]          # the bin: the first 1.2 Mb in 60 kb contigs
    held = own[1_200_000:]             # held-out part of the same genome
    ix, total = _bin(bin_seq, 60_000)
    rng = np.random.default_rng(5)
    rates = {}
    for L, n in ((5000, 300), (20_000, 150), (50_000, 60), (200_000, 60)):
        own_b = for_b = 0
        kw = dict(percentile=99, margin=1)  # the first setting: these synthetic genomes are separated at any margin
        for _ in range(n):
            a = int(rng.integers(0, len(held) - L))
            r = C.check_one(C.tetra_index(held[a:a + L]), L, ix, total, rng, **kw)
            assert r["contig_windows"] == (4 if L == 200_000 else 1) and r["window_length"] == min(L, C.MAX_WINDOW)
            assert np.isfinite(r["ratio"])
            own_b += r["status"] == C.BLOCKED
            a = int(rng.integers(0, len(foreign) - L))
            for_b += C.check_one(C.tetra_index(foreign[a:a + L]), L, ix, total, rng, **kw)["status"] == C.BLOCKED
        rates[L] = (100 * own_b / n, 100 * for_b / n)
    print("false-block rate on own pieces / block rate on foreign pieces (%):", rates)
    for L, (o, f) in rates.items():
        assert o <= 4.0, (L, o)
        assert f >= 90.0, (L, f)


def test_long_contig_two_samples(genomes):
    """A contig of 400 kb into a single-contig bin of 1.2 Mb: windows of the cap (50 kb) from both; the bin holds
    24 of them, so the window keeps the cap; the median of the contig's 8 window distances is compared with the
    99th percentile of 200 of the bin's windows."""
    own, foreign = genomes
    ix, total = _bin(own[:1_200_000], 1_200_000)
    held = own[1_200_000:]
    r = C.check_one(C.tetra_index(held), len(held), ix, total, np.random.default_rng(0))
    assert (r["window_length"], r["contig_windows"], r["windows"]) == (50_000, 8, 200)
    assert r["status"] == C.PASSED
    f = C.check_one(C.tetra_index(foreign), len(foreign), ix, total, np.random.default_rng(0))
    assert f["status"] == C.BLOCKED and f["percentile"] == 100.0
    # a smaller cap: more, shorter windows
    r = C.check_one(C.tetra_index(held), len(held), ix, total, np.random.default_rng(0), max_window=25_000)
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
    one = C.composition_check(asm, cands, members, asm.names, ["A", "B"], seed=1, threads=1)
    four = C.composition_check(asm, cands, members, asm.names, ["A", "B"], seed=1, threads=4)
    perm = np.random.default_rng(0).permutation(len(cands))
    shuf = C.composition_check(asm, [cands[i] for i in perm], members, asm.names, ["A", "B"], seed=1, threads=3)
    back = [None] * len(cands)
    for j, i in enumerate(perm):
        back[i] = shuf[j]
    for a, b, c in zip(one, four, back):
        assert a["status"] == b["status"] == c["status"]
        assert a["percentile"] == b["percentile"] == c["percentile"]
        assert a["threshold"] == b["threshold"] == c["threshold"]
    other = C.composition_check(asm, cands, members, asm.names, ["A", "B"], seed=2, threads=1)
    assert any(a["threshold"] != b["threshold"] for a, b in zip(one, other))
    assert all(r["status"] == C.BLOCKED for r in one[:6])    # the foreign contigs
    assert members and all(r["windows"] == 200 for r in one)


def test_option_off_writes_no_new_columns(base_run):
    assert not any(c.startswith("kmer_") for c in base_run.table("contig_decisions.tsv").columns)
    assert "kmer_check_result" not in json.loads((base_run.out / "params.json").read_text())


def test_option_on_blocks_records_and_exempts(community, base_run, tmp_path, monkeypatch):
    """A blocked inclusion keeps the contig unbinned (status kmer_mismatch, include_contigs.tsv label
    dropped_kmer_mismatch); an exempt contig skips the check; every other decision is that of the run without
    the check."""
    base = base_run.decisions
    included = sorted(c for c, r in base.items() if r["status"] == "included")
    assert len(included) >= 2
    block, exempt = included[0], included[1]
    real = C.composition_check

    def fake(asm, candidates, *a, **k):  # the real check, then the one contig forced to blocked
        res = real(asm, candidates, *a, **k)
        return [dict(r, status=C.BLOCKED) if asm.names[c] == block else r for (c, _), r in zip(candidates, res)]

    monkeypatch.setattr(C, "composition_check", fake)
    ex = tmp_path / "exempt.txt"
    ex.write_text(f"# plasmids\n{exempt}\n\nnot_a_contig\n")
    out = copy_cache(base_run, tmp_path / "out")
    run = run_pipeline(**community.args(out), cache_dir=str(out / "cache"), kmer_check=True,
                       kmer_check_exempt=str(ex))
    d = run.decisions
    assert run.table("contig_decisions.tsv").columns == base_run.table("contig_decisions.tsv").columns + [
        "kmer_check", "kmer_bin", "kmer_percentile", "kmer_windows", "kmer_window_length", "kmer_contig_windows",
        "kmer_distance_ratio"]
    assert d[block]["status"] == "kmer_mismatch" and d[block]["new_bin"] == ""
    assert d[block]["kmer_check"] == "blocked" and d[block]["kmer_bin"] == base[block]["new_bin"]
    assert d[block]["kmer_windows"] == 200
    assert d[exempt]["status"] == "included" and d[exempt]["kmer_check"] == "exempt"
    inc = {r["contig"]: r["confidence"] for r in run.table("include_contigs.tsv").iter_rows(named=True)}
    assert inc[block] == "dropped_kmer_mismatch"
    assert block not in set(run.table("new_contig_bin.tsv")["contig"])
    for c, r in base.items():
        if c != block:
            assert (d[c]["status"], d[c]["new_bin"]) == (r["status"], r["new_bin"]), c
    checked = [r for r in d.values() if r["kmer_check"] not in ("", "exempt")]
    assert checked and all(r["kmer_window_length"] > 0 or r["kmer_check"] == "not_assessable" for r in checked)
    res = json.loads((run.out / "params.json").read_text())["kmer_check_result"]
    assert res["blocked"] == 1 and res["exempt"] == 1 and res["n_exempt_listed"] == 2


def test_exempt_file_needs_the_check(community, tmp_path):
    from epirefine.io import InputError
    ex = tmp_path / "exempt.txt"
    ex.write_text("x\n")
    with pytest.raises(InputError, match="needs --kmer-check"):
        run_pipeline(**community.args(tmp_path / "out"), kmer_check_exempt=str(ex))


def test_run_with_the_check_same_for_any_worker_count(community, base_run, tmp_path):
    """The check's generators are per (contig, bin) from the run seed: 1 and 3 workers give the same files."""
    runs = []
    for w in (1, 3):
        out = copy_cache(base_run, tmp_path / f"w{w}")
        runs.append(run_pipeline(**community.args(out), cache_dir=str(out / "cache"), workers=w, kmer_check=True))
    for f in ("contig_decisions.tsv", "include_contigs.tsv", "new_contig_bin.tsv", "bin_contamination.tsv"):
        assert (runs[0].out / f).read_bytes() == (runs[1].out / f).read_bytes(), f
    d = runs[0].table("contig_decisions.tsv")
    assert (d["kmer_check"] != "").sum() >= 1


def test_no_contig_of_the_bin_as_long_as_the_contig():
    """Bin of eight 30 kb contigs, contig of 40 kb: no 40 kb window fits, so the check is not assessable (windows
    are never shortened: on real samples 7 of 8 shortened checks blocked placements Hi-C agreed with)."""
    rng = np.random.default_rng(3)
    ix, total = _bin(rng.integers(0, 4, 240_000).astype(np.uint8), 30_000)
    r = C.check_one(C.tetra_index(rng.integers(0, 4, 40_000).astype(np.uint8)), 40_000, ix, total,
                    np.random.default_rng(0))
    assert r["status"] == C.NOT_ASSESSABLE and r["window_length"] == 0


def _forced(block_names):
    """composition_check with the named contigs forced to blocked (the real check for every other one)."""
    real = C.composition_check

    def fake(asm, candidates, *a, **k):
        res = real(asm, candidates, *a, **k)
        return [dict(r, status=C.BLOCKED) if asm.names[c] in block_names else r for (c, _), r in zip(candidates, res)]
    return fake


def test_blocked_move_keeps_the_flag(community, base_run, tmp_path, monkeypatch):
    """A blocked move: the contig stays flagged (status contaminant, listed in bin_contamination.tsv, out of its
    bin) and is not placed; with --kmer-check-scope inclusions the same move is not checked and goes ahead."""
    base = base_run.decisions
    moved = sorted(c for c, r in base.items() if r["status"] == "moved")
    if not moved:
        pytest.skip("the synthetic community has no move")
    m = moved[0]
    monkeypatch.setattr(C, "composition_check", _forced({m}))
    out = copy_cache(base_run, tmp_path / "out")
    run = run_pipeline(**community.args(out), cache_dir=str(out / "cache"), kmer_check=True)
    d = run.decisions
    assert d[m]["status"] == "contaminant" and d[m]["new_bin"] == "" and d[m]["kmer_check"] == "blocked"
    assert m in set(run.table("bin_contamination.tsv")["contig"])
    assert m not in set(run.table("new_contig_bin.tsv")["contig"])
    out2 = copy_cache(base_run, tmp_path / "out2")
    run2 = run_pipeline(**community.args(out2), cache_dir=str(out2 / "cache"), kmer_check=True,
                        kmer_check_scope="inclusions")
    d2 = run2.decisions
    assert d2[m]["status"] == "moved" and d2[m]["kmer_check"] == ""
    assert all(r["kmer_check"] == "" for c, r in d2.items() if base[c]["status"] == "moved")


def test_too_small_bins_inside_a_run_block_nothing(community, base_run, tmp_path, monkeypatch):
    """Bins that cannot hold the required disjoint windows: every check is not_assessable and every decision is
    that of the run without the check."""
    monkeypatch.setattr(C, "MIN_WINDOWS", 10 ** 9)
    real = C.composition_check
    monkeypatch.setattr(C, "composition_check", lambda *a, **k: real(*a, **dict(k, min_windows=10 ** 9)))
    out = copy_cache(base_run, tmp_path / "out")
    run = run_pipeline(**community.args(out), cache_dir=str(out / "cache"), kmer_check=True)
    d, base = run.decisions, base_run.decisions
    checked = [r for r in d.values() if r["kmer_check"] != ""]
    assert checked and all(r["kmer_check"] == "not_assessable" for r in checked)
    for c, r in base.items():
        assert (d[c]["status"], d[c]["new_bin"]) == (r["status"], r["new_bin"]), c


def test_exemption_names_matched_are_logged(community, base_run, tmp_path):
    ex = tmp_path / "exempt.txt"
    ex.write_text("no_such_contig\n")
    out = copy_cache(base_run, tmp_path / "out")
    run = run_pipeline(**community.args(out), cache_dir=str(out / "cache"), kmer_check=True, kmer_check_exempt=str(ex))
    res = json.loads((run.out / "params.json").read_text())["kmer_check_result"]
    assert res["n_exempt_listed"] == 1 and res["n_exempt_matched"] == 0
