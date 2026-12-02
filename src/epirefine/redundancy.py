"""Sequence redundancy between a contig and a bin, from FracMinHash sketches of canonical k-mers.

Methylation can't tell a genome from a strain variant of it (same MTases, same methylome), so an
unbinned contig that duplicates sequence already in a bin (a strain variant, a haplotig) looks like
a perfect member. Including it adds duplicated marker genes, i.e. contamination by CheckM's
measure, without adding completeness (dev log D21). The containment of the contig's k-mers in the
bin's k-mers measures that: about 0.81 at 99% identity, 0.53 at 97% and 0.34 at 95% for k = 21.
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .model import _cores

K = 21
SCALE = 50  # keep k-mers whose hash falls in the lowest 1/SCALE of the range
_MASK = (1 << (2 * K)) - 1
_MAXHASH = np.uint64((1 << 64) // SCALE)


def _hash(x: np.ndarray) -> np.ndarray:
    """splitmix64 finaliser: a cheap, well-mixed 64-bit hash."""
    x = x.astype(np.uint64)
    with np.errstate(over="ignore"):
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        x = x ^ (x >> np.uint64(31))
    return x


def sketch(codes: np.ndarray) -> np.ndarray:
    """Sorted unique hashes of the sampled canonical k-mers of an encoded sequence (codes 0-3, 4 = N)."""
    n = len(codes) - K + 1
    if n <= 0:
        return np.empty(0, np.uint64)
    c = codes.astype(np.uint64)
    fwd = np.zeros(n, np.uint64)
    rev = np.zeros(n, np.uint64)
    bad = np.zeros(n, bool)
    for j in range(K):
        x = c[j:j + n]
        fwd = (fwd << np.uint64(2)) | (x & np.uint64(3))
        rev |= (np.uint64(3) - (x & np.uint64(3))) << np.uint64(2 * j)  # reverse complement, read backwards
        bad |= codes[j:j + n] == 4
    h = _hash(np.minimum(fwd, rev))
    return np.unique(h[(h < _MAXHASH) & ~bad])


def containment(query: np.ndarray, target: np.ndarray) -> float:
    """Share of the query's sampled k-mers that occur in the target sketch."""
    if len(query) == 0:
        return 0.0
    return float(np.isin(query, target, assume_unique=True).mean())


# --redundancy-order: how the inclusion candidates of one bin are compared with it. "coverage" (default since the
# version after 0.13.0) and "probability" are sequential: each accepted candidate joins the bin's k-mers before the
# next one is compared. "independent" (the default up to 0.13.0) compares every candidate with the given bin only.
REDUNDANCY_ORDERS = ("coverage", "probability", "independent")
ORDER_ALIASES = {"sequential": "probability"}   # the name of "probability" up to 0.13.0


def normalise_order(order: str) -> str:
    order = ORDER_ALIASES.get(order, order)
    if order not in REDUNDANCY_ORDERS:
        raise ValueError(f"unknown redundancy order {order!r}; one of {', '.join(REDUNDANCY_ORDERS)}")
    return order


def candidate_ranks(order: str, contig_ids, p, coverage_fold=None, length=None, names=None) -> np.ndarray | None:
    """Rank (0 = compared first) of each inclusion candidate within its bin under a redundancy order; None for
    "independent".

    coverage: |log(contig coverage / bin coverage)| ascending (the coverage_fold of the placement warnings; NaN, 0
    and inf last), ties by placement probability (higher first), then length (longer first), then contig name.
    probability: placement probability (higher first), ties by the contig's position in the assembly (the order of
    "sequential" up to 0.13.0).
    """
    order = normalise_order(order)
    n = len(contig_ids)
    if order == "independent":
        return None
    p = np.asarray(p, float)
    if order == "probability":
        keys = sorted(range(n), key=lambda i: (-p[i], int(contig_ids[i])))
    else:
        f = np.asarray(coverage_fold, float)
        with np.errstate(divide="ignore", invalid="ignore"):
            d = np.abs(np.log(f))
        d = np.where(np.isfinite(d), d, np.inf)
        ln = np.asarray(length, float)
        keys = sorted(range(n), key=lambda i: (d[i], -p[i], -ln[i], str(names[i])))
    rank = np.empty(n, np.int64)
    rank[np.asarray(keys, np.int64)] = np.arange(n)
    return rank


def inclusion_redundancy_detail(asm, candidates: list[tuple[int, int]], members: dict[int, list[int]],
                                rank: np.ndarray | None = None, max_redundancy: float = 1.0,
                                min_share: float = 0.1, max_listed: int = 5):
    """Containment of each (contig id, bin) candidate in that bin, and, for each candidate at or above
    max_redundancy, the contigs that hold its k-mers.

    rank None: every candidate is compared with the bin's members as given. rank given (lower first): the
    candidates of a bin are taken in that order and each one accepted (containment below max_redundancy) joins the
    bin's k-mers before the next is compared, so two unbinned copies of one sequence (strain copies, haplotigs, a
    plasmid assembled twice) are not both included.

    Returns (containment, overlaps): overlaps[i] is a list of (contig id, share of the candidate's sampled k-mers
    found in that contig), largest first, of the members or accepted candidates holding at least min_share of them
    (at most max_listed; the largest one when none reaches min_share); empty for a candidate below max_redundancy.
    """
    out = np.zeros(len(candidates))
    overlaps: list[list[tuple[int, float]]] = [[] for _ in candidates]
    by_bin: dict[int, list[int]] = {}
    for i, (_, b) in enumerate(candidates):
        by_bin.setdefault(b, []).append(i)

    def work(item):  # one bin at a time; numpy releases the GIL, so bins run on threads
        b, idx = item
        own_ids = list(members.get(b, []))
        own_sk = [sketch(np.asarray(asm.seq(c))) for c in own_ids]
        bin_sk = np.unique(np.concatenate(own_sk or [np.empty(0, np.uint64)]))
        flat = None   # (hashes, owner index) of the bin's contigs, rebuilt when an accepted candidate joins

        def who(sk):
            nonlocal flat
            if flat is None:
                flat = (np.concatenate(own_sk or [np.empty(0, np.uint64)]),
                        np.repeat(np.arange(len(own_sk)), [len(x) for x in own_sk]).astype(np.int64))
            h, o = flat
            if len(sk) == 0 or len(h) == 0:
                return []
            share = np.bincount(o[np.isin(h, sk)], minlength=len(own_sk)) / len(sk)
            top = np.argsort(-share, kind="stable")
            keep = [j for j in top[:max_listed] if share[j] >= min_share] or [int(top[0])]
            return [(int(own_ids[j]), float(share[j])) for j in keep if share[j] > 0]

        seq_order = idx if rank is None else sorted(idx, key=lambda i: rank[i])
        for i in seq_order:
            sk = sketch(np.asarray(asm.seq(candidates[i][0])))
            out[i] = containment(sk, bin_sk)
            if out[i] >= max_redundancy:
                overlaps[i] = who(sk)
            elif rank is not None:
                bin_sk = np.union1d(bin_sk, sk)
                own_ids.append(candidates[i][0]); own_sk.append(sk); flat = None

    with ThreadPoolExecutor(min(16, _cores())) as ex:
        list(ex.map(work, by_bin.items()))
    return out, overlaps


def inclusion_redundancy(asm, candidates: list[tuple[int, int]], members: dict[int, list[int]],
                         priority: np.ndarray | None = None, max_redundancy: float = 1.0) -> np.ndarray:
    """Containment of each (contig id, bin) candidate in that bin's current members' sequence.

    priority[i] (higher first) and max_redundancy < 1: the candidates of a bin are taken in that order (the
    "probability" order) and each accepted one joins the bin's k-mers before the next is compared. Without priority
    every candidate is compared with the given members only. inclusion_redundancy_detail also takes the coverage
    order and says which contigs hold a declined candidate's k-mers.
    """
    rank = None
    if priority is not None:
        rank = candidate_ranks("probability", [c for c, _ in candidates], priority)
    return inclusion_redundancy_detail(asm, candidates, members, rank, max_redundancy)[0]
