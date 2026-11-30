"""The contig coverage (median reads per motif site) taken part by part (pipeline.contig_coverage): the median the
query over all site-cache parts at once gives, also for contigs whose sites are split across parts and under the
half-site rule n * (1 + half) of --strand-sites groups."""
import numpy as np
import polars as pl
import pytest


def _old(parts):
    """The query of 0.13.0 as first built: every part at once."""
    n_site = pl.col("n") * (1 + pl.col("half")) if "half" in pl.scan_parquet(parts).collect_schema().names() else pl.col("n")
    return dict(pl.scan_parquet(parts).group_by("contig").agg(n_site.median()).collect().iter_rows())


@pytest.mark.parametrize("half", [True, False])
def test_coverage_median_per_part_is_the_median_over_all_parts(tmp_path, half):
    from epirefine.pipeline import contig_coverage
    from epirefine.sites import SITE_SCHEMA
    rng = np.random.default_rng(4)
    rows = []
    # contig 0: split across three parts with an even number of sites (the median is the mean of the two middle
    # values, which sit in different parts); contig 1: split across two parts, odd count; contigs 2-9 in one part
    layout = {0: [(0, 5), (1, 4), (3, 7)], 1: [(1, 6), (2, 3)]}
    layout.update({c: [(c % 4, int(rng.integers(1, 30)))] for c in range(2, 10)})
    for c, pieces in layout.items():
        for part, k in pieces:
            for _ in range(k):
                rows.append((part, c, int(rng.integers(0, 4)), int(rng.integers(0, 10**6)), int(rng.integers(1, 80)),
                             0, int(rng.random() < 0.3)))
    df = pl.DataFrame(rows, schema=["part", "contig", "group", "pos", "n", "k", "half"], orient="row")
    df = df.with_columns(pl.col("k").clip(upper_bound=pl.col("n")))
    parts = []
    for p in range(4):
        d = df.filter(pl.col("part") == p).sample(fraction=1.0, shuffle=True, seed=p)
        cols = [pl.col(c).cast(t) for c, t in SITE_SCHEMA.items()] + ([pl.col("half").cast(pl.Int8)] if half else [])
        f = tmp_path / f"part{p}.parquet"
        d.select(cols).write_parquet(f)
        parts.append(str(f))
    new, old = contig_coverage(parts), _old(parts)
    assert new == old and set(new) == set(range(10))
    assert all(isinstance(v, float) for v in new.values())
    # the split contig: the median of all its sites, the half rule applied
    s = df.filter(pl.col("contig") == 0)
    v = (s["n"] * (1 + s["half"])) if half else s["n"]
    assert new[0] == float(np.median(v.to_numpy()))
