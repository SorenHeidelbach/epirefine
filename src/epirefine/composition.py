"""Composition of a placed contig against its bin: tetranucleotide distance and GC (placement warnings).

Methylation places a contig into the bin whose methylome it matches. Genomes that share their motifs (or carry
none) can match a bin they do not belong to, and a contig the binner left out is often atypical for its genome
(plasmid, phage, island). Sequence composition is independent of methylation. Two measures per placement, both
against pieces of the bin's own sequence of the contig's length, so that they need no model of how composition
varies and do not rely on the bin having many contigs. Neither blocks anything: they feed the warnings of the
decision table (user, 2026-11-27: "Add a warnings cokumns and put all warnings there. Also use the kmer as a
warning. Report the magnitude of the divergence").

  1. B's profile: the counts of the 136 canonical tetranucleotides (a 4-mer and its reverse complement counted
     together) over all of B's sequence (its given contigs that are not flagged).
  2. Window length: W = L when L < 2 `max_window`, else W = `max_window` (user, 2026-11-26: above a length cap,
     sample windows from both the contig and the bin). B must hold at least `min_windows` disjoint windows of
     length W inside its contigs (sum over contigs of floor(length / W)); otherwise the placement is not assessable
     (the reference values must come from independent stretches of sequence).
  3. Reference windows: `n_windows` windows of length W from B, start positions uniform over all positions where
     a window fits inside one contig (longer contigs give proportionally more windows; a single-contig bin gives
     windows along that contig). The same windows serve both measures.
  4. K-mer: each window's Euclidean distance between its frequency vector and that of B with the window's counts
     taken out (the window is compared with the rest of its bin, as c is compared with a bin it is not part of).
     c's statistic: for L < 2 `max_window`, the distance of the whole contig to B's whole profile; for longer
     contigs, the median distance of its k = floor(L / W) disjoint windows (tiling centred on c), so that a long
     contig counts as far from B only when more than half of it is. `kmer_distance_ratio` = c's statistic divided
     by the `percentile`-th (99th) percentile of the windows' distances: 1 = at the edge of the bin's own range.
     A null made of medians of k bin windows was rejected (it needs many independent stretches of k W in B; own
     pieces of 200-500 kb then lay beyond it in 3-11% of checks, development isolates, design note
     kmer_inclusion_check_2026-11-26).
  5. GC: G+C over A+C+G+T (N not counted) of each window, and of c (the whole contig, or the median of its k
     windows as above). `gc_z` = (c's GC - the windows' mean GC) / their standard deviation.

Randomness: one generator per (contig, bin) pair, seeded from the run seed and the two names, so the result does
not depend on the order of the placements or the number of threads.
"""
from __future__ import annotations

import hashlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np

N_CANON = 136  # canonical tetranucleotides (256 4-mers, 16 of them their own reverse complement)
N_WINDOWS = 200
# the k-mer ratio's reference: the 99th percentile of the windows' distances (user, 2026-11-26)
PERCENTILE = 99.0
# a bin must hold this many disjoint windows of the length used: with 5 (a bin of 5 x L), pieces of the bin's own
# genome lay beyond the 99th percentile in 9-14% of checks, with 20 in 3-7%, with a whole genome in 1-3%
# (development isolates, design note kmer_inclusion_check_2026-11-26)
MIN_WINDOWS = 20
# longest window: own-window distances fall with length up to about 100-200 kb and then level off (regional
# variation); a genome of 5 Mb holds 100 disjoint windows of 50 kb (design note)
MAX_WINDOW = 50_000


def _canonical_table() -> np.ndarray:
    """4-mer code (2 bits per base, first base most significant) -> canonical index 0..135."""
    canon = np.empty(256, np.int64)
    for x in range(256):
        b = [(x >> s) & 3 for s in (6, 4, 2, 0)]
        rc = ((3 - b[3]) << 6) | ((3 - b[2]) << 4) | ((3 - b[1]) << 2) | (3 - b[0])
        canon[x] = min(x, rc)
    _, idx = np.unique(canon, return_inverse=True)
    return idx.astype(np.uint8)


_CANON = _canonical_table()
assert int(_CANON.max()) == N_CANON - 1


def tetra_index(codes: np.ndarray) -> np.ndarray:
    """Canonical tetranucleotide index (0..135) at every position of an encoded sequence (codes 0-3, 4 = N);
    N_CANON where the 4-mer holds an N. Length len(codes) - 3 (empty when shorter than 4)."""
    codes = np.asarray(codes)
    n = len(codes) - 3
    if n <= 0:
        return np.empty(0, np.uint8)
    c = codes & np.uint8(3)
    x = (c[:n] << 6) | (c[1:n + 1] << 4) | (c[2:n + 2] << 2) | c[3:n + 3]
    out = _CANON[x]
    bad = codes > 3
    if bad.any():
        out[bad[:n] | bad[1:n + 1] | bad[2:n + 2] | bad[3:n + 3]] = N_CANON
    return out


def window_counts(ix: np.ndarray, start: int, length: int) -> np.ndarray:
    """Tetranucleotide counts of the window [start, start + length) of a sequence whose tetra_index is ix."""
    return np.bincount(ix[start:start + length - 3], minlength=N_CANON + 1)[:N_CANON]


def gc_fraction(codes: np.ndarray, start: int, length: int) -> float:
    """G+C over A+C+G+T of the window [start, start + length) of an encoded sequence (codes 0-3 = ACGT, 4 = N);
    NaN without any A, C, G or T."""
    n = np.bincount(codes[start:start + length], minlength=5)
    acgt = int(n[:4].sum())
    return float(n[1] + n[2]) / acgt if acgt else np.nan


def _freq(counts: np.ndarray) -> np.ndarray:
    s = counts.sum(-1, keepdims=True)
    return counts / np.maximum(s, 1)


def disjoint_windows(lengths: np.ndarray, w: int) -> int:
    """How many disjoint windows of length w fit inside the contigs (each window inside one contig)."""
    return int((np.asarray(lengths, np.int64) // max(int(w), 1)).sum())


def window_length(contig_length: int, bin_lengths: np.ndarray, min_windows: int = MIN_WINDOWS,
                  max_window: int = MAX_WINDOW) -> int:
    """W (see the module text): L below 2 max_window, else max_window; 0 when B cannot hold min_windows disjoint
    windows of that length (not assessable)."""
    L = int(contig_length)
    W = L if L < 2 * int(max_window) else int(max_window)
    return W if W > 3 and disjoint_windows(bin_lengths, W) >= min_windows else 0


def pair_rng(seed: int, contig: str, bin_name: str) -> np.random.Generator:
    """The generator of one (contig, bin) check: from the run seed and the two names only."""
    h = hashlib.sha256(f"{contig}\t{bin_name}".encode()).digest()
    return np.random.default_rng([int(seed), int.from_bytes(h[:8], "little"), int.from_bytes(h[8:16], "little")])


def _empty(W: int = 0) -> dict:
    return {"assessable": False, "percentile": np.nan, "windows": 0, "window_length": W, "contig_windows": 0,
            "distance": np.nan, "threshold": np.nan, "ratio": np.nan, "gc": np.nan, "gc_mean": np.nan,
            "gc_sd": np.nan, "gc_z": np.nan}


def measure_one(contig_codes: np.ndarray, contig_ix: np.ndarray, contig_length: int, bin_codes: list[np.ndarray],
                bin_ix: list[np.ndarray], bin_total: np.ndarray, rng: np.random.Generator, n_windows: int = N_WINDOWS,
                percentile: float = PERCENTILE, min_windows: int = MIN_WINDOWS, max_window: int = MAX_WINDOW) -> dict:
    """One contig (codes contig_codes, tetra_index contig_ix) against a bin (codes and tetra_index of each of its
    contigs, and its total tetranucleotide counts bin_total). Returns: assessable; the percentile (share of the
    windows' distances below c's statistic, in %), the number of windows, the window length, the number of the
    contig's windows (1 = the whole contig); c's k-mer statistic, the threshold (the percentile-th percentile of
    the windows' distances) and their ratio; c's GC, the windows' mean and standard deviation of GC, and gc_z."""
    lengths = np.array([len(x) for x in bin_codes], np.int64)
    L = int(contig_length)
    W = window_length(L, lengths, min_windows, max_window)
    if W == 0:
        return _empty()
    # reference windows: start positions uniform over every position where a window of W fits in one contig
    n_starts = np.maximum(lengths - W + 1, 0)
    cum = np.cumsum(n_starts)
    u = rng.integers(0, cum[-1], size=n_windows)
    which = np.searchsorted(cum, u, side="right")
    offs = u - (cum[which] - n_starts[which])
    win = np.stack([window_counts(bin_ix[k], int(o), W) for k, o in zip(which, offs)])
    rest = bin_total[None, :] - win
    ref = np.sqrt(((_freq(win) - _freq(rest)) ** 2).sum(1))
    wgc = np.array([gc_fraction(bin_codes[k], int(o), W) for k, o in zip(which, offs)])
    prof = _freq(bin_total)
    k = L // W
    if k < 2:
        # the whole contig (W = L)
        d = float(np.sqrt(((_freq(window_counts(contig_ix, 0, L)) - prof) ** 2).sum()))
        cgc = gc_fraction(contig_codes, 0, L)
        k = 1
    else:
        # the median over c's k disjoint windows
        o = (L - k * W) // 2
        cw = np.stack([window_counts(contig_ix, o + j * W, W) for j in range(k)])
        d = float(np.median(np.sqrt(((_freq(cw) - prof[None, :]) ** 2).sum(1))))
        cgc = float(np.nanmedian([gc_fraction(contig_codes, o + j * W, W) for j in range(k)]))
    thr = float(np.percentile(ref, percentile))
    ratio = d / thr if thr > 0 else np.inf
    ok = np.isfinite(wgc)
    gmean = float(wgc[ok].mean()) if ok.sum() >= 2 else np.nan
    gsd = float(wgc[ok].std(ddof=1)) if ok.sum() >= 2 else np.nan
    # a bin whose windows all have the same GC gives no scale: no z (empty), rather than an infinite one
    gz = (cgc - gmean) / gsd if np.isfinite(cgc) and np.isfinite(gsd) and gsd > 0 else np.nan
    return {"assessable": True, "percentile": 100.0 * float((ref < d).mean()), "windows": n_windows,
            "window_length": W, "contig_windows": k, "distance": d, "threshold": thr, "ratio": ratio,
            "gc": cgc, "gc_mean": gmean, "gc_sd": gsd, "gc_z": gz}


def composition_measures(asm, candidates: list[tuple[int, int]], members: dict[int, list[int]], names: list[str],
                         bin_names: list[str], seed: int, n_windows: int = N_WINDOWS, percentile: float = PERCENTILE,
                         min_windows: int = MIN_WINDOWS, max_window: int = MAX_WINDOW, threads: int = 1) -> list[dict]:
    """measure_one for every (contig id, bin) candidate; members: bin -> contig ids of its sequence. names: contig
    names by id (asm.names). One bin at a time (its tetranucleotide indices held only while its candidates are
    measured); bins on threads (numpy releases the GIL). The result does not depend on threads."""
    out: list[dict] = [None] * len(candidates)  # type: ignore[list-item]
    by_bin: dict[int, list[int]] = {}
    for i, (_, b) in enumerate(candidates):
        by_bin.setdefault(b, []).append(i)

    def work(item):
        b, idx = item
        bin_codes = [np.asarray(asm.seq(c)) for c in members.get(b, [])]
        bin_codes = [x for x in bin_codes if len(x) >= 4]
        bin_ix = [tetra_index(x) for x in bin_codes]
        total = (np.sum([np.bincount(x, minlength=N_CANON + 1)[:N_CANON] for x in bin_ix], axis=0)
                 if bin_ix else np.zeros(N_CANON, np.int64))
        for i in idx:
            c = candidates[i][0]
            if not bin_ix:
                out[i] = _empty()
                continue
            codes = np.asarray(asm.seq(c))
            out[i] = measure_one(codes, tetra_index(codes), int(asm.lengths[c]), bin_codes, bin_ix, total,
                                 pair_rng(seed, names[c], bin_names[b]), n_windows=n_windows, percentile=percentile,
                                 min_windows=min_windows, max_window=max_window)

    items = sorted(by_bin.items())
    if threads <= 1:
        for it in items:
            work(it)
    else:
        with ThreadPoolExecutor(threads) as ex:
            list(ex.map(work, items))
    return out
