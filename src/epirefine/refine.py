"""Bin refinement: contamination detection for binned contigs and inclusion of unbinned ones.

Inputs are the calibrated log-likelihoods of each contig under every bin (binned contigs scored
against their own bin leave-one-out) and under an unbinned genome ("unknown"):
    Z[i, h] = S[i, h] / T,   Zu[i] = Su[i] / T.

Two mixtures, with their weights estimated from the data by EM (MAP with a Beta prior):

  unbinned contig i:  from bin h with prob (1 - p_u) / H, from an unbinned genome with prob p_u
                      p_u = fraction of unbinned contigs whose genome has no bin
  binned contig i in bin b:  belongs to b with prob 1 - eps; otherwise it is foreign, coming from
                      another bin or an unbinned genome in the proportions above
                      eps = contamination rate of the binning

Decisions:
  * contaminant  if P(foreign | data) >= contamination_threshold;
  * a contaminant or an unbinned contig is included into bin h if P(h | data, not its old bin)
    >= include_threshold (default 0.9; include_threshold_unmethylated, 0.95, for a bin without detected
    methylation), unless the redundancy check drops it afterwards (pipeline.run).
  * include_contigs.tsv lists the candidates with P >= 0.5 under Nanomotif's confidence labels (CONFIDENCE:
    high >= 0.95, medium >= 0.8, low >= 0.5). The labels are not the decision rule: at the default threshold
    an inclusion at 0.9-0.95 is applied and reads "medium_confidence". Applied inclusions are those in
    new_contig_bin.tsv (status included / moved in contig_decisions.tsv).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl
from scipy.special import expit, logsumexp

from .model import credible_set, log_bins

CONFIDENCE = ((0.95, "high_confidence"), (0.8, "medium_confidence"), (0.5, "low_confidence"))
# include_contigs.tsv, column confidence: the candidate reached the inclusion threshold but the bin already
# holds its sequence (redundancy check), so it was not added
DROPPED_REDUNDANT = "dropped_redundant"


def em_weight(l_in: np.ndarray, l_out: np.ndarray, a: float = 1.0, b: float = 1.0, iters: int = 500,
              tol: float = 1e-8, can_be_out: np.ndarray | None = None) -> tuple[float, np.ndarray]:
    """MAP weight w of the mixture (1 - w) P_in + w P_out from per-item log-likelihoods.

    Beta(a, b) prior on w. Returns w and each item's responsibility P(out | data).
    can_be_out[i] = False: item i cannot be "out" whatever its likelihoods (it counts as "in" in the
    estimate of w); the returned responsibilities are still the likelihood-based ones for every item.
    """
    if len(l_in) == 0:
        return (a - 1) / max(a + b - 2, 1e-12) if a + b > 2 else 0.5, np.zeros(0)
    d = l_out - l_in
    ok = np.ones(len(d)) if can_be_out is None else np.asarray(can_be_out, float)
    w = 0.5
    for _ in range(iters):
        r = expit(np.log(w) - np.log1p(-w) + d) * ok
        new = (r.sum() + a - 1) / (len(r) + a + b - 2)
        new = float(np.clip(new, 1e-6, 1 - 1e-6))
        if abs(new - w) < tol:
            w = new
            break
        w = new
    return w, expit(np.log(w) - np.log1p(-w) + d)


@dataclass
class Refinement:
    p_unknown: float
    eps: float
    p_foreign: np.ndarray      # [N] P(foreign | data) for testable binned contigs, nan otherwise
    best_alt: np.ndarray       # [N] best explanation other than the contig's own bin (H = unknown)
    p_best_alt: np.ndarray     # [N] its probability given that the contig is foreign / unbinned
    contaminant: np.ndarray    # [N] bool (P(foreign) above threshold and a methylome difference)
    candidate: np.ndarray      # [N] bool: unbinned, or flagged contaminant
    include_bin: np.ndarray    # [N] bin index to include into (high confidence), -1 otherwise
    Su: np.ndarray | None = None     # [N] log P(contig | unbinned genome) as used


def refine(S: np.ndarray, Su: np.ndarray, given: np.ndarray, testable: np.ndarray, temperature: float,
           contamination_threshold: float = 0.5, include_threshold: float = 0.9,
           eps_prior=(1.0, 19.0), p_unknown_prior=(1.0, 1.0), p_unknown: float | None = None,
           methylome_difference: np.ndarray | None = None, min_difference: float = 0.4,
           decidable: np.ndarray | None = None, unmethylated_bins: np.ndarray | None = None,
           include_threshold_unmethylated: float = 0.95, Zu: np.ndarray | None = None,
           eps_gated: bool = False, empty_bins: np.ndarray | None = None,
           can_call: np.ndarray | None = None) -> Refinement:
    """given[i] = bin index of contig i, -1 if unbinned; testable[i] = binned and scored leave-one-out.
    With one bin only (H = 1) no binned contig is tested for contamination (eps is NaN); unbinned contigs are
    still tested for inclusion into it.
    decidable[i] = False: no decision about contig i at all (e.g. coverage too low): it is neither
    flagged nor included and doesn't enter the estimates of p_unknown and the contamination rate.
    can_call[i] = False (with decidable[i] True): contig i enters those estimates but gets no call (the call gate,
    --min-contig-coverage and --min-contig-length, is stricter than the estimate gate since 0.13: the estimates
    keep learning from contigs of 5x and 1 kb while calls need 10x and 5 kb). Its P(foreign) is not reported (NaN).
    None = every decidable contig may get a call.

    unmethylated_bins[h] = True for bins with no detected methylation: inclusion into them needs
    include_threshold_unmethylated. Such a bin is matched by any contig that shows no methylation at
    the listed motifs, including contigs of genomes without a bin whose own motifs are not in the list
    (Nanomotif sees only bins): all 4 wrong placements on the monoculture set were orphan genomes put
    into methylation-poor bins at P 0.905-0.918.

    methylome_difference[i]: over motif groups, the largest distance between the bin's methylated
    fraction and contig i's 95% credible interval for its own. A contaminant must clear its bin by at
    least min_difference in some group: a foreign genome has a different set of MTases (a motif
    methylated in one, not the other), whereas small consistent shifts over many sites are
    within-genome variation that the likelihood alone reads as overwhelming evidence (dev log D20).

    Zu[i]: the unknown hypothesis' tempered log-score (model.unknown_logit: every explanation tempered, then
    mixed); when given, Su is not used.

    eps_gated (--eps-gated): the contamination rate counts only contigs that can be flagged, i.e. that clear
    min_difference. Without it eps is estimated before the gate withdraws its flags, so contigs the gate
    clears (73% of the likelihood-only flags on human_gut, D20) still raise the prior odds of "foreign"
    for every other contig, and the reported rate is a discordance rate, not a contamination rate.
    """
    N, H = S.shape
    T = np.asarray(temperature, float)  # scalar or one per contig
    Z = S / (T[:, None] if T.ndim == 1 else T)
    Zu = Su / T if Zu is None else np.asarray(Zu, float)
    dec = np.ones(N, bool) if decidable is None else np.asarray(decidable, bool)
    call = dec if can_call is None else dec & np.asarray(can_call, bool)
    testable = testable & dec
    unb = (given < 0) & dec
    # p_u from the unbinned contigs: "some bin, uniformly" vs "an unbinned genome"
    l_bins = logsumexp(Z, axis=1) - log_bins(H, T)
    if p_unknown is None:
        p_unknown, _ = em_weight(l_bins[unb], Zu[unb], *p_unknown_prior)
    lpu, lpb = np.log(p_unknown), np.log1p(-p_unknown)

    # alternatives to the contig's own bin: other bins (uniform) and unknown
    own = np.where(given >= 0, given, 0)
    # built in one [N, H + 1] array and turned into p_alt in place (same operations in the same order as
    # concatenate([Zx + lpb - log(n_alt), Zu + lpu]) and exp(alt_logits - l_alt), which held four more
    # arrays of that size: 2.3 GB each for 581,835 contigs x 495 bins)
    n_alt = np.where(given >= 0, H - 1, H)
    alt_logits = np.empty((N, H + 1))
    alt_logits[:, :H] = Z
    alt_logits[np.arange(N)[given >= 0], own[given >= 0]] = -np.inf  # exclude the own bin
    alt_logits[:, :H] += lpb
    if H > 1:
        alt_logits[:, :H] -= np.asarray(log_bins(n_alt, T))[:, None]
    # one bin only: a binned contig has no other bin to come from (n_alt = 0; -inf - log(0) made every
    # probability NaN). Its row stays -inf here and is settled below; unbinned contigs have n_alt = 1.
    alt_logits[:, H] = Zu + lpu
    l_alt = logsumexp(alt_logits, axis=1)
    alt_logits -= l_alt[:, None]
    p_alt = np.exp(alt_logits, out=alt_logits)
    del alt_logits
    best_alt = p_alt.argmax(1)
    p_best_alt = p_alt.max(1)
    if H == 1:
        # Contamination detection is skipped: with a single bin "foreign" could only mean "a genome without a
        # bin", and neither the contamination rate nor the calibration (which tests bins against each other)
        # was built or measured for that question. Binned contigs are left untested (P(foreign) NaN like every
        # untested contig, never flagged); the only alternative to their bin is "unknown", with probability 1.
        b = given >= 0
        testable = testable & ~b
        best_alt[b], p_best_alt[b] = H, 1.0

    p_foreign = np.full(N, np.nan)
    t = testable & (given >= 0)
    gate_ok = None
    # (--eps-gated; one implementation: em_weight's can_be_out)
    if eps_gated and methylome_difference is not None:
        gate_ok = methylome_difference[t] >= min_difference
    eps, r = em_weight(Z[t, own[t]], l_alt[t], *eps_prior, can_be_out=gate_ok)
    if H == 1:
        eps = np.nan  # not estimated (params.json: null)
    p_foreign[t] = r
    p_foreign[~call] = np.nan  # in the estimate of eps, but no call: no P(foreign) reported
    contaminant = np.zeros(N, bool)
    contaminant[t] = r >= contamination_threshold
    contaminant &= call
    if methylome_difference is not None:
        contaminant &= methylome_difference >= min_difference

    candidate = (unb & call) | contaminant  # only contigs that may get a call
    thr = np.full(N, include_threshold)
    if unmethylated_bins is not None:
        to_bin = best_alt < H
        thr[to_bin] = np.where(np.asarray(unmethylated_bins)[best_alt[to_bin]], include_threshold_unmethylated, include_threshold)
    include_bin = np.where(candidate & (best_alt < H) & (p_best_alt >= thr), best_alt, -1)
    if empty_bins is not None and np.any(empty_bins):
        # a bin without a single motif site has no profile (it equals the population prior, i.e. the community
        # draw): its posterior is its prior share, which passes the threshold when p_unknown is near 0. Nothing
        # is included into it (review 01, finding 7).
        include_bin[(include_bin >= 0) & np.asarray(empty_bins)[np.maximum(include_bin, 0)]] = -1
    return Refinement(float(p_unknown), float(eps), p_foreign, best_alt, p_best_alt, contaminant, candidate,
                      include_bin, Zu * T)


def regional_pattern(llrs: list[np.ndarray], switch: float = 0.05, iters: int = 100, weights=None):
    """Is a long contig its bin's, foreign, or a mixture of the two along its length?

    llrs[u]: per 50 kb chunk of contig u, in order, log p(chunk | foreign) - log p(chunk | its bin) (from
    the robust host-profile fit, bin profile without the chunk). Three explanations:
        member   every chunk belongs to the bin            log L = 0
        foreign  every chunk is foreign                     log L = sum llr
        mixed    a two-state chain along the contig (switch probability `switch` per chunk), excluding
                 the two pure paths
    with mixture weights estimated by EM over all contigs. On ZymoFecal every flag that Hi-C contradicts
    on a contig >= 150 kb had foreign and bin-like chunks (17-83% foreign: islands, chimeric joins), while
    the Hi-C-confirmed contaminants were foreign in every chunk; whole-contig scores mixed the two.
    weights: fixed prior weights of the three explanations (no EM), e.g. tied to the model's p_unknown.
    Returns (posterior [U, 3] for member/foreign/mixed, per contig the chunk posterior of 'foreign' under
    the mixed explanation, the weights).
    """
    from scipy.special import logsumexp as lse
    ls, l1s = np.log(switch), np.log1p(-switch)
    T = np.array([[l1s, ls], [ls, l1s]])
    L = np.zeros((len(llrs), 3))
    chunk_post = []
    for u, x in enumerate(llrs):
        x = np.asarray(x, float)
        n = len(x)
        em = np.stack([np.zeros(n), x], 1)  # emissions: bin, foreign
        a = np.zeros((n, 2)); b = np.zeros((n, 2))
        a[0] = np.log(0.5) + em[0]
        for k in range(1, n):
            a[k] = lse(a[k - 1][:, None] + T, axis=0) + em[k]
        for k in range(n - 2, -1, -1):
            b[k] = lse(T + (em[k + 1] + b[k + 1])[None, :], axis=1)
        total = lse(a[-1])
        pure = np.logaddexp(np.log(0.5) + (n - 1) * l1s, np.log(0.5) + (n - 1) * l1s + x.sum())
        mixed = total + np.log(max(-np.expm1(min(pure - total, 0.0)), 1e-300))
        L[u] = (0.0, x.sum(), mixed)
        g = a + b
        chunk_post.append(np.exp(g[:, 1] - lse(g, axis=1)))
    if weights is None:
        w = np.full(3, 1 / 3)
        for _ in range(iters):
            z = L + np.log(w)[None]
            r = np.exp(z - lse(z, axis=1, keepdims=True))
            w = np.clip(r.mean(0), 1e-4, None); w /= w.sum()
    else:
        w = np.clip(np.asarray(weights, float), 1e-6, None); w /= w.sum()
    z = L + np.log(w)[None]
    return np.exp(z - lse(z, axis=1, keepdims=True)), chunk_post, w


def withdraw_as_mixed(post: np.ndarray, rule: str = "largest") -> np.ndarray:
    """Which flags the regional model withdraws, from post[u] = P(member, foreign, mixed).

    "largest": mixed is the most probable of the three explanations. "vs_foreign" (up to 0.10.x): mixed is
    more probable than foreign, whatever the member term, so a contig whose chunks all look like the bin's
    (member near 1, foreign and mixed both near 0) could be labelled mixed too.
    """
    post = np.asarray(post, float).reshape(-1, 3)
    out = post[:, 2] > post[:, 1]
    if rule == "largest":
        out &= post[:, 2] > post[:, 0]
    elif rule != "vs_foreign":
        raise ValueError(f"unknown regional withdrawal rule {rule!r}")
    return out


def flagged_share_per_bin(given: np.ndarray, contaminant: np.ndarray, judged: np.ndarray, length: np.ndarray,
                          n_bins: int) -> np.ndarray:
    """Per bin: share of the judged sequence (contigs that could be flagged) that is flagged."""
    length = np.asarray(length, float)
    bin_bp = np.bincount(given[judged], weights=length[judged], minlength=n_bins)
    flag_bp = np.bincount(given[contaminant], weights=length[contaminant], minlength=n_bins)
    return np.divide(flag_bp, bin_bp, out=np.zeros(n_bins), where=bin_bp > 0)


def confidence(p: float) -> str:
    return next((name for lo, name in CONFIDENCE if p >= lo), "")


def bin_evidence_table(bins: list[str], summary, n_sites_group: np.ndarray, given: np.ndarray,
                       lo_methylated: float = 0.5, hi_unmethylated: float = 0.5) -> pl.DataFrame:
    """Per bin: is there methylation evidence for its methylome?

    methylated               some motif group's 95% interval lies above lo_methylated
    no_methylation_detected  every group with sites is confidently below hi_unmethylated (an
                             unmethylated genome: still a profile other bins can be told from)
    no_methylation_evidence  neither: the intervals are too wide to say (too few sites or reads)
    """
    mean, lo, hi, _ = summary
    sites = np.zeros((len(bins), n_sites_group.shape[1]), np.int64)
    for b in range(len(bins)):
        sel = given == b
        if sel.any():
            sites[b] = n_sites_group[sel].sum(0)
    rows = []
    for b, name in enumerate(bins):
        has = sites[b] > 0
        meth = has & (lo[b] >= lo_methylated)
        unmeth = has & (hi[b] < hi_unmethylated)
        status = ("methylated" if meth.any() else
                  "no_methylation_detected" if has.any() and unmeth[has].all() else "no_methylation_evidence")
        rows.append({"bin": name, "status": status, "groups_with_sites": int(has.sum()),
                     "groups_methylated": int(meth.sum()), "groups_confidently_unmethylated": int(unmeth.sum()),
                     "groups_undetermined": int((has & ~meth & ~unmeth).sum()), "sites": int(sites[b].sum())})
    return pl.DataFrame(rows)


def write_outputs(out, contigs: list[str], lengths: dict, given: np.ndarray, bins: list[str], ref: Refinement,
                  n_sites: np.ndarray, sole: set, P: np.ndarray, methylome_difference: np.ndarray | None = None,
                  redundancy: np.ndarray | None = None, evidence: np.ndarray | None = None, min_evidence: float = 3.0,
                  coverage: np.ndarray | None = None, low_coverage: np.ndarray | None = None,
                  too_short: np.ndarray | None = None, regional: dict | None = None, withhold_candidates: bool = False,
                  warnings: dict | None = None, evidence_reverse: np.ndarray | None = None,
                  redundant_with: np.ndarray | None = None):
    """Nanomotif-compatible files + epirefine's per-contig decision table. withhold_candidates (the calibration
    guard fired, so the run makes no call): include_contigs.tsv is written with its header and no row, so that no
    candidate reads as an inclusion to a tool that applies the file by its confidence labels. warnings (placement
    warnings, placement_warnings.py): its columns are appended to the decision table; empty outside placements.
    """
    H = len(bins)
    labels = bins + ["unknown"]
    given_lbl = np.array([bins[g] if g >= 0 else "" for g in given], dtype=object)
    length = np.array([lengths[c] for c in contigs])
    bin_len = {b: 0 for b in bins}
    bin_n = {b: 0 for b in bins}
    for g, L in zip(given_lbl, length):
        if g:
            bin_len[g] += int(L); bin_n[g] += 1

    ci = np.flatnonzero(ref.contaminant)
    pl.DataFrame({
        "contig": [contigs[i] for i in ci], "bin": [given_lbl[i] for i in ci], "method": ["epirefine"] * len(ci),
        "cluster": [labels[ref.best_alt[i]] for i in ci], "bin_cluster": [given_lbl[i] for i in ci],
        "bin_length": [bin_len[given_lbl[i]] for i in ci], "n_contigs_bin": [bin_n[given_lbl[i]] for i in ci],
        "fraction_contigs": [1 / bin_n[given_lbl[i]] for i in ci],
        "fraction_length": [length[i] / bin_len[given_lbl[i]] for i in ci],
        "p_contaminant": ref.p_foreign[ci], "p_cluster": ref.p_best_alt[ci],
    }, schema_overrides={"contig": pl.Utf8, "bin": pl.Utf8, "method": pl.Utf8, "cluster": pl.Utf8,
                         "bin_cluster": pl.Utf8}).write_csv(out / "bin_contamination.tsv", separator="\t",
                                                            float_precision=4)

    kept = [(c, given_lbl[i]) for i, c in enumerate(contigs) if given_lbl[i] and not ref.contaminant[i]]
    pl.DataFrame(kept, schema={"contig": pl.Utf8, "bin": pl.Utf8}, orient="row").sort("bin", "contig").write_csv(
        out / "decontaminated_contig_bin.tsv", separator="\t")

    # candidates whose inclusion (or move) the redundancy check dropped: redundancy is measured only for
    # contigs that reached the inclusion threshold, and their include_bin is reset to -1 afterwards
    dropped = (np.zeros(len(contigs), bool) if redundancy is None
               else ~np.isnan(redundancy) & (ref.include_bin < 0))
    rows = []
    listed = ref.candidate & (ref.best_alt < H) & (ref.p_best_alt >= CONFIDENCE[-1][0]) & (not withhold_candidates)
    for i in np.flatnonzero(listed):
        p = float(ref.p_best_alt[i])
        # a dropped candidate is not added to any bin, so it must not read as a high-confidence inclusion
        rows.append({"contig": contigs[i], "bin": given_lbl[i] or "unbinned", "assigned_bin": labels[ref.best_alt[i]],
                     "method": "epirefine", "prob": p, "mean_prob": p,
                     "confidence": DROPPED_REDUNDANT if dropped[i] else confidence(p)})
    pl.DataFrame(rows, schema={"contig": pl.Utf8, "bin": pl.Utf8, "assigned_bin": pl.Utf8, "method": pl.Utf8,
                               "prob": pl.Float64, "mean_prob": pl.Float64, "confidence": pl.Utf8}).sort(
        "confidence", "contig").write_csv(out / "include_contigs.tsv", separator="\t", float_precision=4)

    new = kept + [(contigs[i], bins[ref.include_bin[i]]) for i in np.flatnonzero(ref.include_bin >= 0)]
    pl.DataFrame(new, schema={"contig": pl.Utf8, "bin": pl.Utf8}, orient="row").sort("bin", "contig").write_csv(
        out / "new_contig_bin.tsv", separator="\t")

    status = np.where(given >= 0, "kept", "unbinned").astype(object)
    status[ref.contaminant] = "contaminant"
    for i, c in enumerate(contigs):
        if c in sole:
            status[i] = "sole_contig_of_bin"
    # an unbinned contig whose inclusion was dropped by the redundancy check. A flagged binned contig whose
    # move was dropped stays "contaminant": it is removed from its bin and listed in bin_contamination.tsv
    status[dropped & (given < 0)] = "redundant"
    status[(ref.include_bin >= 0) & (given < 0)] = "included"
    status[(ref.include_bin >= 0) & (given >= 0)] = "moved"
    if evidence is not None:
        # kept / unbinned only because nothing could be seen: say so (expected log BF vs the unknown genome below
        # min_evidence, or no sites at all). evidence_reverse (unbinned contigs): the
        # reverse direction, unknown over the best bin; such a contig has no evidence only when both are low
        e = np.nan_to_num(evidence, nan=0.0)
        if evidence_reverse is not None:
            e = np.fmax(e, np.nan_to_num(evidence_reverse, nan=0.0))
        weak = np.isin(status, ["kept", "unbinned"]) & ~(e >= min_evidence)
        status[weak] = "no_methylation_evidence"
    if low_coverage is not None:
        # coverage too low: no decision was made about these contigs (binned or not)
        status[low_coverage] = "low_coverage"
    if too_short is not None:
        # shorter than min_contig_length: no decision either
        status[too_short] = "too_short"
    if regional is not None:
        # flagged by the whole-contig score, but along its length partly the bin's and partly foreign:
        # kept in its bin, foreign segments reported
        status[regional["mixed"]] = "mixed"
    new_bin = np.array([bins[ref.include_bin[i]] if ref.include_bin[i] >= 0
                        else (given_lbl[i] if given[i] >= 0 and not ref.contaminant[i] else "")
                        for i in range(len(contigs))], dtype=object)
    table = pl.DataFrame({
        "contig": contigs, "length": length, "n_sites": n_sites, "given_bin": given_lbl, "status": status,
        "new_bin": new_bin, "p_contaminant": ref.p_foreign,
        "methylome_difference": methylome_difference if methylome_difference is not None else np.full(len(contigs), np.nan),
        "redundancy_with_bin": redundancy if redundancy is not None else np.full(len(contigs), np.nan),
        # the contigs (given members, or candidates accepted before it) holding the k-mers of a candidate dropped by
        # the redundancy check, as name:share; empty elsewhere
        "redundant_with": (list(redundant_with) if redundant_with is not None else [""] * len(contigs)),
        "best_alternative": [labels[k] for k in ref.best_alt], "p_best_alternative": ref.p_best_alt,
        "map": [labels[k] for k in P.argmax(1)], "p_map": P.max(1), "p_unknown": P[:, -1],
        "credible_set_95": [",".join(credible_set(row, labels)) for row in P],
        "expected_evidence": evidence if evidence is not None else np.full(len(contigs), np.nan),
        "expected_evidence_reverse": (evidence_reverse if evidence_reverse is not None
                                      else np.full(len(contigs), np.nan)),
        "coverage": coverage if coverage is not None else np.full(len(contigs), np.nan),
        "p_regional_foreign": regional["p"][:, 1] if regional is not None else np.full(len(contigs), np.nan),
        "p_regional_mixed": regional["p"][:, 2] if regional is not None else np.full(len(contigs), np.nan),
        "foreign_segments": regional["segments"] if regional is not None else [""] * len(contigs),
        "segment_bins": regional["segment_bins"] if regional is not None else [""] * len(contigs),
    })
    if warnings is not None:
        # placement warnings: the three magnitudes of every placement (empty where not assessable or not placed),
        # then the warnings themselves; the Nanomotif-compatible files are unchanged
        placed = warnings["placed"]

        def col(name):
            v = np.asarray(warnings[name], float)
            return pl.Series(name, [float(x) if p and not np.isnan(x) else None for x, p in zip(v, placed)],
                             pl.Float64)
        table = table.with_columns(col("coverage_fold"), col("gc_z"), col("kmer_distance_ratio"),
                                   pl.Series("warnings", list(warnings["warnings"]), pl.Utf8))
        ctx = warnings.get("context")
        if ctx is not None:
            # context of flags and inclusions (item 8 of 2026-11-27): against the contig's own bin (flag, move) or
            # the bin it is included into; empty elsewhere
            rows = ctx["context_rows"]

            def num(name):
                v = np.asarray(ctx[name], float)
                return pl.Series(name, [float(x) if r and not np.isnan(x) else None for x, r in zip(v, rows)], pl.Float64)

            def cnt(name):
                return pl.Series(name, [int(x) if r else None for x, r in zip(ctx[name], rows)], pl.Int64)
            table = table.with_columns(
                pl.Series("context_bin", [b if r else None for b, r in zip(ctx["context_bin"], rows)], pl.Utf8),
                num("coverage_ratio"), num("gc_difference"), cnt("host_motifs_methylated"),
                cnt("host_motifs_unmethylated"), cnt("host_motifs_no_sites"))
    table.write_csv(out / "contig_decisions.tsv", separator="\t", float_precision=4)
