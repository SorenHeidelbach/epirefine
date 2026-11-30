"""The compiled pileup reader under every --strand-sites rule: the site part files it makes are those of the Python
pass byte for byte (same files, same rows in the same order), on synthetic pileups read whole, in byte ranges and
from BGZF, with any block size and flush size of the Python pass, and through extract_sites with several workers.

The motif sets put the cases of the strand rules side by side: palindromes, a base whose two strands are sites of
different motif groups (the A of GATC inside ATCGAT), a cytosine matched by a 5mC and a 4mC group (CCWGG m and
21839), overlapping and bipartite motifs, complement pairs, and contigs shorter than a motif. The pileups hold
zero-coverage rows, unknown modification codes, comments, contigs not in the assembly and assembly contigs with no
rows."""
import random

import polars as pl
import pytest

from kernels_reference import MOTIF_SETS, bgzf, make_assembly, make_cfg, pileup_text
from epirefine import sites
from epirefine.sites import EncodedAssembly, extract_sites, split_pileup

pytestmark = pytest.mark.skipif(not __import__("epirefine._kernels", fromlist=["supports"]).supports(
    "pileup_reader_strand_sites"), reason="this build has no strand rules in the compiled reader")

RULES = ["sum", "groups", "auto", "split"]
# the strand cases planted next to the random sequence (see the module notes)
CASES = ["ATCGATC", "GATCGATC", "TCGATCGA", "CCAGGCC", "CCTGGCCAGG", "GGCCTGG", "GAAGCTTC", "GCAGATCTGC"]
MOTIFS = {
    "strands": [("GATC", 1, "a"), ("ATCGAT", 0, "a"), ("TCGA", 3, "a"), ("CCWGG", 1, "m"), ("CCWGG", 1, "21839"),
                ("GGCC", 2, "21839"), ("GAAGNNNNNGCT", 2, "a"), ("AGCNNNNNCTTC", 0, "a"), ("GCANNNNNNTGC", 2, "a"),
                ("RGATCY", 2, "a")],
    "degenerate": MOTIF_SETS["degenerate"],
    "long": MOTIF_SETS["long"],
}


def _input(tmp_path, name, seed, n_contigs=40, random_groups=False):
    rng = random.Random(f"{name}-{seed}")
    motifs = MOTIFS[name]
    contigs = make_assembly(rng, motifs, n_contigs=n_contigs, sizes=(1, 5, 60, 400, 2500))
    for i, c in enumerate(list(contigs)[: len(CASES)]):  # the strand cases, also at contig ends
        s = contigs[c]
        contigs[c] = CASES[i] + s + CASES[-1 - i] if len(s) > 4 else CASES[i]
    cfg = make_cfg(contigs, motifs, tmp_path / f"asm_{name}_{seed}",
                   random_groups=random.Random(seed) if random_groups else None)
    order = list(contigs)
    rng.shuffle(order)
    text = pileup_text(rng, contigs, order=order[:-2])
    plain = tmp_path / f"{name}_{seed}.bed"
    plain.write_bytes(text)
    gz = tmp_path / f"{name}_{seed}.bed.gz"
    gz.write_bytes(bgzf(text, 3000))
    return cfg, plain, gz


def _both(cfg, path, a, b, out, block, flush, monkeypatch):
    """Part files of the Python pass and of the compiled reader for one range."""
    monkeypatch.setenv("EPIREFINE_RS", "0")
    py = sites._run_range(cfg, str(path), a, b, str(out / "py"), block, flush)
    monkeypatch.setenv("EPIREFINE_RS", "1")
    assert sites._rs(cfg) is not None
    rs = sites._run_range(cfg, str(path), a, b, str(out / "rs"), block, flush)
    return py, rs


def _same_files(py, rs):
    assert [p[-12:] for p in py["parts"]] == [p[-12:] for p in rs["parts"]]
    for x, y in zip(py["parts"], rs["parts"]):
        with open(x, "rb") as fx, open(y, "rb") as fy:
            assert fx.read() == fy.read(), f"{x} and {y} differ"
    assert py["contigs"] == rs["contigs"] and py["first"] == rs["first"] and py["last"] == rs["last"]


@pytest.mark.parametrize("rule", RULES)
@pytest.mark.parametrize("name", list(MOTIFS))
def test_same_part_files_whole_file(tmp_path, monkeypatch, name, rule):
    cfg, plain, gz = _input(tmp_path, name, 0, random_groups=name == "long")
    cfg = dict(cfg, strand_sites=rule)
    for f in (plain, gz):
        out = tmp_path / f"o_{f.name}"
        out.mkdir()
        py, rs = _both(cfg, f, 0, -1, out, 1 << 24, 10 ** 9, monkeypatch)
        _same_files(py, rs)
        rows = pl.concat([pl.read_parquet(p) for p in py["parts"]])
        assert rows.height > 100
        assert ("half" in rows.columns) == (rule in ("groups", "auto"))
        if name == "strands" and rule in ("groups", "auto"):
            assert rows["half"].sum() > 0  # the cases split occurrences


@pytest.mark.parametrize("rule", ["groups", "sum", "auto"])
def test_same_part_files_in_ranges_blocks_and_flushes(tmp_path, monkeypatch, rule):
    """Byte ranges of a plain file and of a BGZF file, Python blocks small enough to cut contigs, and flush sizes that
    make many part files: the reader ends its batches where the Python pass ends its parts."""
    cfg, plain, gz = _input(tmp_path, "strands", 1, n_contigs=60)
    cfg = dict(cfg, strand_sites=rule)
    k = 0
    for f in (plain, gz):
        for n_parts in (3, 7):
            ranges = split_pileup(f, n_parts, min_size=0)
            assert len(ranges) > 1
            for block in (4000, 50_000):
                for flush in (1, 300):
                    for a, b in ranges:
                        out = tmp_path / f"r{k}"
                        out.mkdir()
                        k += 1
                        py, rs = _both(cfg, f, a, b, out, block, flush, monkeypatch)
                        _same_files(py, rs)
    assert k > 20


@pytest.mark.parametrize("rule", ["groups", "split"])
def test_extract_sites_same_files_for_any_number_of_workers(tmp_path, monkeypatch, rule):
    cfg, plain, gz = _input(tmp_path, "degenerate", 2, n_contigs=50)
    asm = EncodedAssembly(cfg["asm_dir"])
    from epirefine.motifs import Motif
    motifs = [Motif(*m) for m in cfg["motifs"]]
    real = sites.split_pileup
    monkeypatch.setattr(sites, "split_pileup", lambda path, n, min_size=0: real(path, n, min_size=0))
    rows = None
    for f in (plain, gz):
        for workers in (1, 3):
            files = {}
            for rs in ("0", "1"):
                monkeypatch.setenv("EPIREFINE_RS", rs)
                out = tmp_path / f"x_{f.name}_{workers}_{rs}"
                log = []
                parts = extract_sites(asm, f, motifs, cfg["group_of"], cfg["motif_rank"], out, workers=workers,
                                      log=log.append, strand_sites=rule)
                assert ("(compiled reader)" in log[0]) == (rs == "1")
                files[rs] = parts
            assert [p.rsplit("/", 1)[1] for p in files["0"]] == [p.rsplit("/", 1)[1] for p in files["1"]]
            for x, y in zip(files["0"], files["1"]):
                with open(x, "rb") as fx, open(y, "rb") as fy:
                    assert fx.read() == fy.read()
            got = pl.concat([pl.read_parquet(p) for p in files["1"]]).sort(pl.all())
            if rows is None:
                rows = got
            assert got.equals(rows)  # the same rows from any number of workers and either input
