"""Tetranucleotide composition check on placements (inclusions of unbinned contigs, moves of flagged ones).

Methylation places a contig into the bin whose methylome it matches. Genomes that share their motifs (or carry
none) can match a bin they do not belong to. Sequence composition is independent evidence: a genome's
tetranucleotide frequencies are nearly constant along it and differ between most genomes.

The check asks whether contig c (length L) is as close to bin B in composition as pieces of B's own sequence of
the same length are. It needs no model of how composition varies, and it does not rely on B having many contigs:

  1. B's profile: the counts of the 136 canonical tetranucleotides (a 4-mer and its reverse complement counted
     together) over all of B's sequence (its given contigs that are not flagged).
  2. Reference distances: draw `n_windows` windows of length W from B, start positions uniform over all positions
     where a window fits inside one contig (longer contigs give proportionally more windows; a single-contig bin
     gives windows along that contig). For each window, the Euclidean distance between its frequency vector and
     the frequency vector of B with the window's counts taken out (the window is compared with the rest of its bin,
     as c is compared with a bin it is not part of).
  3. c's distance to B's whole profile, the same way. When W < L (below), c is cut into floor(L / W)
     non-overlapping windows of length W, centred on c, and its distance is the median of theirs.
  4. Blocked when c's distance exceeds the `percentile`-th percentile of the reference distances. By construction a
     piece of B's own genome is blocked in about (100 - percentile)% of checks.

Window length. W = L when B can hold at least `min_windows` disjoint windows of length L inside its contigs
(sum over contigs of floor(length / L)). Otherwise W is the largest length for which it can (so the reference
distances come from at least `min_windows` independent stretches of sequence, never from one stretch seen many
times); a bin that cannot hold `min_windows` disjoint windows of `min_window_length` bp is not assessable and
blocks nothing.

Euclidean distance between frequency vectors: frequency vectors of equal-length windows have comparable sampling
noise, and the reference windows have the same length as what they are compared with, so no noise model is needed;
the comparison is a rank (percentile), so the scale of the distance does not matter.

Randomness: one generator per (contig, bin) pair, seeded from the run seed and the two names, so the result does
not depend on the order of the checks or the number of threads.
"""
from __future__ import annotations

import hashlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np

N_CANON = 136  # canonical tetranucleotides (256 4-mers, 16 of them their own reverse complement)
PASSED, BLOCKED, NOT_ASSESSABLE, EXEMPT = "passed", "blocked", "not_assessable", "exempt"
N_WINDOWS, PERCENTILE = 200, 99.0
# a bin must hold this many disjoint windows: with 5 (a bin of 5 x L), pieces of the bin's own genome were blocked in
# 9-14% of checks, with 20 in 3-7%, with a whole genome in 1-3% (development isolates, design note of 2026-11-26)
MIN_WINDOWS = 20
MIN_WINDOW_LENGTH = 1000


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


def _freq(counts: np.ndarray) -> np.ndarray:
    s = counts.sum(-1, keepdims=True)
    return counts / np.maximum(s, 1)


def disjoint_windows(lengths: np.ndarray, w: int) -> int:
    """How many disjoint windows of length w fit inside the contigs (each window inside one contig)."""
    return int((np.asarray(lengths, np.int64) // max(int(w), 1)).sum())


def window_length(contig_length: int, bin_lengths: np.ndarray, min_windows: int, min_window_length: int) -> int:
    """W (see the module text); 0 when the bin is not assessable."""
    L = int(contig_length)
    if disjoint_windows(bin_lengths, L) >= min_windows:
        return L
    lo, hi = 0, L - 1  # disjoint_windows is non-increasing in w: the largest w in [1, L) with enough windows
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if disjoint_windows(bin_lengths, mid) >= min_windows:
            lo = mid
        else:
            hi = mid - 1
    return lo if lo >= min(min_window_length, L) and lo > 3 else 0


def pair_rng(seed: int, contig: str, bin_name: str) -> np.random.Generator:
    """The generator of one (contig, bin) check: from the run seed and the two names only."""
    h = hashlib.sha256(f"{contig}\t{bin_name}".encode()).digest()
    return np.random.default_rng([int(seed), int.from_bytes(h[:8], "little"), int.from_bytes(h[8:16], "little")])


def check_one(contig_ix: np.ndarray, contig_length: int, bin_ix: list[np.ndarray], bin_total: np.ndarray,
              rng: np.random.Generator, n_windows: int = N_WINDOWS, percentile: float = PERCENTILE,
              min_windows: int = MIN_WINDOWS, min_window_length: int = MIN_WINDOW_LENGTH) -> dict:
    """One check of a contig (tetra_index contig_ix) against a bin (tetra_index of each of its contigs, bin_ix, and
    its total counts bin_total). Returns status, percentile (share of the reference distances below c's, in %),
    the number of reference windows, the window length, c's distance and the threshold distance."""
    lengths = np.array([len(x) + 3 for x in bin_ix], np.int64)
    W = window_length(contig_length, lengths, min_windows, min_window_length)
    res = {"status": NOT_ASSESSABLE, "percentile": np.nan, "windows": 0, "window_length": W,
           "distance": np.nan, "threshold": np.nan}
    if W == 0:
        return res
    # reference windows: start positions uniform over every position where a window of W fits in one contig
    n_starts = np.maximum(lengths - W + 1, 0)
    cum = np.cumsum(n_starts)
    u = rng.integers(0, cum[-1], size=n_windows)
    which = np.searchsorted(cum, u, side="right")
    offs = u - (cum[which] - n_starts[which])
    win = np.stack([window_counts(bin_ix[k], int(o), W) for k, o in zip(which, offs)])
    rest = bin_total[None, :] - win
    ref = np.sqrt(((_freq(win) - _freq(rest)) ** 2).sum(1))
    prof = _freq(bin_total)
    L = int(contig_length)
    if W >= L:
        d = float(np.sqrt(((_freq(np.bincount(contig_ix, minlength=N_CANON + 1)[:N_CANON]) - prof) ** 2).sum()))
    else:
        k = L // W
        o = (L - k * W) // 2
        cw = np.stack([window_counts(contig_ix, o + j * W, W) for j in range(k)])
        d = float(np.median(np.sqrt(((_freq(cw) - prof[None, :]) ** 2).sum(1))))
    thr = float(np.percentile(ref, percentile))
    res.update(status=BLOCKED if d > thr else PASSED, percentile=100.0 * float((ref < d).mean()), windows=n_windows,
               distance=d, threshold=thr)
    return res


def composition_check(asm, candidates: list[tuple[int, int]], members: dict[int, list[int]], names: list[str],
                      bin_names: list[str], seed: int, n_windows: int = N_WINDOWS, percentile: float = PERCENTILE,
                      min_windows: int = MIN_WINDOWS, min_window_length: int = MIN_WINDOW_LENGTH,
                      threads: int = 1) -> list[dict]:
    """check_one for every (contig id, bin) candidate; members: bin -> contig ids of its sequence. names: contig
    names by id (asm.names). One bin at a time (its tetranucleotide indices held only while its candidates are
    checked); bins on threads (numpy releases the GIL). The result does not depend on threads."""
    out: list[dict] = [None] * len(candidates)  # type: ignore[list-item]
    by_bin: dict[int, list[int]] = {}
    for i, (_, b) in enumerate(candidates):
        by_bin.setdefault(b, []).append(i)

    def work(item):
        b, idx = item
        bin_ix = [tetra_index(np.asarray(asm.seq(c))) for c in members.get(b, [])]
        bin_ix = [x for x in bin_ix if len(x)]
        total = (np.sum([np.bincount(x, minlength=N_CANON + 1)[:N_CANON] for x in bin_ix], axis=0)
                 if bin_ix else np.zeros(N_CANON, np.int64))
        for i in idx:
            c = candidates[i][0]
            if not bin_ix:
                out[i] = {"status": NOT_ASSESSABLE, "percentile": np.nan, "windows": 0, "window_length": 0,
                          "distance": np.nan, "threshold": np.nan}
                continue
            out[i] = check_one(tetra_index(np.asarray(asm.seq(c))), int(asm.lengths[c]), bin_ix, total,
                               pair_rng(seed, names[c], bin_names[b]), n_windows=n_windows, percentile=percentile,
                               min_windows=min_windows, min_window_length=min_window_length)

    items = sorted(by_bin.items())
    if threads <= 1:
        for it in items:
            work(it)
    else:
        with ThreadPoolExecutor(threads) as ex:
            list(ex.map(work, items))
    return out
