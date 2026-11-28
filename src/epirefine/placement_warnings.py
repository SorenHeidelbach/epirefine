"""Warnings on placements: how far a placed contig is from its new bin in coverage, GC and k-mer composition.

User, 2026-11-27: "Add a warnings cokumns and put all warnings there. Also use the kmer as a warning. Report the
magnitude of the divergence". A placement is the inclusion of an unbinned contig or the move of a flagged one. For
every placement three magnitudes are measured against the bin the contig is placed into, and written as numbers
whether a warning fires or not, so that a user can apply another cut-off:

- coverage_fold: the contig's coverage (EpiRefine's own: median reads per motif site) divided by the bin's
  length-weighted mean coverage over its contigs as given (before refinement; contigs with coverage 0 left out).
  A single-contig bin is compared with its one contig. Empty when no contig of the bin has coverage.
- gc_z: the contig's GC against 200 windows of its own length from the bin (composition.py; empty when the bin
  cannot hold 20 disjoint windows of that length).
- kmer_distance_ratio: the contig's tetranucleotide distance to the bin over the 99th percentile of the bin's own
  windows' distances (composition.py; same windows; empty when not assessable).

A warning fires when coverage_fold >= `coverage_fold` or <= 1 / `coverage_fold`, |gc_z| > `gc_z`, or
kmer_distance_ratio >= `kmer_ratio`. The column `warnings` lists them in this fixed order, separated by ";", each as
name=magnitude with no spaces:

  coverage=3.4x_above_bin   coverage=4.1x_below_bin   gc=+5.2sd   gc=-4.3sd   kmer=1.8x_bin_range

A warning does not say that the placement is wrong: multi-copy plasmids and phages often differ in coverage and
composition from their host, and the contigs a binner leaves out are often the atypical parts of a genome. Nothing
is blocked. On six real community samples (previously run; exploratory) placed contigs were 20-60 times as often
outliers as kept bin members at the same cut-off, and half or more of those carried a plasmid or virus sign
(design note coverage_gc_filter_whatif_2026-11-27).
"""
from __future__ import annotations

import numpy as np

# default cut-offs (design note coverage_gc_filter_whatif_2026-11-27, six real samples, exploratory): coverage 3x
# either way warned 6.4% of placements and 0.1% of kept bin members; GC |z| > 4 7.9% and 0.3%. K-mer 1.5: beyond
# the bin's own range by half again (supervising session's proposal, 2026-11-27)
COVERAGE_FOLD, GC_Z, KMER_RATIO = 3.0, 4.0, 1.5
ORDER = ("coverage", "gc", "kmer")


def bin_mean_coverage(coverage: np.ndarray, lengths: np.ndarray, given: np.ndarray, n_bins: int) -> np.ndarray:
    """Length-weighted mean coverage of each bin over its contigs as given (given = bin index, -1 unbinned);
    contigs with coverage 0 (no motif site, or no reads) left out; NaN for a bin with none."""
    cov = np.asarray(coverage, float)
    w = np.asarray(lengths, float)
    use = (given >= 0) & np.isfinite(cov) & (cov > 0)
    num = np.bincount(given[use], weights=cov[use] * w[use], minlength=n_bins)
    den = np.bincount(given[use], weights=w[use], minlength=n_bins)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / np.maximum(den, 1e-300), np.nan)


def _num(x: float) -> str:
    return "inf" if np.isinf(x) else f"{x:.1f}"


def warning_items(coverage_fold: float, gc_z: float, kmer_ratio: float, cut_coverage: float = COVERAGE_FOLD,
                  cut_gc: float = GC_Z, cut_kmer: float = KMER_RATIO) -> list[str]:
    """The warnings of one placement, in the fixed order coverage, gc, kmer; NaN (not assessable) gives none."""
    out = []
    f = coverage_fold
    if np.isfinite(f) or np.isinf(f):
        if f >= cut_coverage:
            out.append(f"coverage={_num(f)}x_above_bin")
        elif f <= 1.0 / cut_coverage:
            out.append(f"coverage={_num(1.0 / f) if f > 0 else 'inf'}x_below_bin")
    if not np.isnan(gc_z) and abs(gc_z) > cut_gc:
        out.append(f"gc={'+' if gc_z > 0 else '-'}{_num(abs(gc_z))}sd")
    if not np.isnan(kmer_ratio) and kmer_ratio >= cut_kmer:
        out.append(f"kmer={_num(kmer_ratio)}x_bin_range")
    return out


def format_warnings(items: list[str]) -> str:
    """The cell of the column warnings: items joined by ';' (empty when there is none)."""
    return ";".join(items)


def parse_warnings(cell: str) -> dict[str, str]:
    """name -> magnitude text of a warnings cell (the inverse of format_warnings; for readers and tests)."""
    return dict(item.split("=", 1) for item in cell.split(";") if item) if cell else {}
