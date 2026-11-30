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


def flag_context(i_ref: np.ndarray, ref_bin: np.ndarray, coverage: np.ndarray, lengths: np.ndarray, gc: np.ndarray,
                 given: np.ndarray, n_bins: int, bin_methylated: np.ndarray, n_sites_group: np.ndarray,
                 phi_contig: np.ndarray) -> dict:
    """Context of flags and placements (contig-model review 2026-11-27, genomics critique rank 2; user list item 8:
    "Beside each flag: coverage ratio, GC difference, and whether the host's motifs are unmethylated or absent").
    Reported only, nothing blocked.

    For the contigs i_ref, each against the bin ref_bin[i] (its own bin for a flag or move, the bin it is placed into
    for an inclusion), with the contig itself left out of the bin's numbers:
      coverage_ratio   the contig's coverage over the bin's length-weighted mean coverage (contigs as given, coverage
                       0 left out, as bin_mean_coverage);
      gc_difference    the contig's GC minus the bin's (G+C over A+C+G+T of all its contigs as given), in percentage
                       points;
      host_motifs_methylated / _unmethylated / _no_sites   of the bin's methylated motif groups (bin_methylated
                       [H, M]), how many have sites on the contig that read methylated (the contig's level >= 0.5),
                       that read unmethylated, and how many have no site on the contig. All of a bin's motifs
                       unmethylated with sites present suggests another host (or a contaminant of the culture); all
                       without sites says nothing about the host either way.
    Returns arrays over all contigs (NaN / -1 outside i_ref)."""
    n = len(coverage)
    cov = np.asarray(coverage, float)
    L = np.asarray(lengths, float)
    out = {"coverage_ratio": np.full(n, np.nan), "gc_difference": np.full(n, np.nan),
           "host_motifs_methylated": np.full(n, -1), "host_motifs_unmethylated": np.full(n, -1),
           "host_motifs_no_sites": np.full(n, -1)}
    use_c = (given >= 0) & np.isfinite(cov) & (cov > 0)
    cnum = np.bincount(given[use_c], weights=cov[use_c] * L[use_c], minlength=n_bins)
    cden = np.bincount(given[use_c], weights=L[use_c], minlength=n_bins)
    use_g = (given >= 0) & np.isfinite(gc)
    gnum = np.bincount(given[use_g], weights=gc[use_g] * L[use_g], minlength=n_bins)
    gden = np.bincount(given[use_g], weights=L[use_g], minlength=n_bins)
    for i in np.asarray(i_ref, np.int64):
        b = int(ref_bin[i])
        if b < 0:
            continue
        own = given[i] == b
        cn, cd = cnum[b] - (cov[i] * L[i] if own and use_c[i] else 0.0), cden[b] - (L[i] if own and use_c[i] else 0.0)
        if cd > 0 and cn > 0 and np.isfinite(cov[i]):
            out["coverage_ratio"][i] = cov[i] / (cn / cd)
        gn, gd = gnum[b] - (gc[i] * L[i] if own and use_g[i] else 0.0), gden[b] - (L[i] if own and use_g[i] else 0.0)
        if gd > 0 and np.isfinite(gc[i]):
            out["gc_difference"][i] = 100.0 * (gc[i] - gn / gd)
        m = bin_methylated[b]
        has = n_sites_group[i] > 0
        out["host_motifs_methylated"][i] = int((m & has & (phi_contig[i] >= 0.5)).sum())
        out["host_motifs_unmethylated"][i] = int((m & has & (phi_contig[i] < 0.5)).sum())
        out["host_motifs_no_sites"][i] = int((m & ~has).sum())
    return out
