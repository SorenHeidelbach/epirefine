from __future__ import annotations

import argparse
import sys
import traceback

from . import composition, placement_warnings
from .calibrate import DEFAULT_LENGTHS


class _Help(argparse.HelpFormatter):
    """Shows the default of every option that takes a value, unless its help text already states one
    (options that are estimated or calibrated when not given say so in words)."""

    def _get_help_string(self, action):
        text = action.help or ""
        if "default" in text or action.default in (None, argparse.SUPPRESS) or action.nargs == 0:
            return text
        d = action.default
        return f"{text} (default: {','.join(map(str, d)) if isinstance(d, (tuple, list)) else d})"


def build_parser() -> argparse.ArgumentParser:
    from . import __version__
    ap = argparse.ArgumentParser(prog="epirefine", description="Bin refinement from nanopore methylation: flags "
                                 "contaminating contigs in bins and places unbinned contigs into bins. "
                                 "Run 'epirefine run --help' for the inputs and options.")
    ap.add_argument("--version", action="version", version=f"epirefine {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="refine bins: contamination detection and contig inclusion", formatter_class=_Help,
                       description="Refine bins: flag binned contigs whose methylation contradicts their bin and "
                                   "place unbinned contigs into the bin their methylation fits. Progress is "
                                   "written to standard output.")
    g = r.add_argument_group("inputs and output")
    g.add_argument("--assembly", required=True,
                   help="assembly FASTA (.fasta or .fasta.gz); contig names are the first word of each header and "
                        "must be those used in the pileup and the contig-bin table")
    g.add_argument("--pileup", required=True, help="modkit pileup bedMethyl (.bed or .bed.gz) of reads mapped to the "
                                                   "assembly, rows of each contig together, no header line")
    g.add_argument("--contig-bin", required=True, help="contig<TAB>bin, tab-separated, no header")
    g.add_argument("--motifs", required=True,
                   help="Nanomotif bin-motifs.tsv, or any TSV with columns motif, mod_type (a = 6mA, m = 5mC, "
                        "21839 = 4mC, h = 5hmC) and mod_position (0-based); only the motif set is used")
    g.add_argument("--out", required=True, help="output directory (created; existing files in it are overwritten)")

    g = r.add_argument_group("decisions")
    g.add_argument("--contamination-threshold", type=float, default=0.5,
                   help="flag a binned contig as contamination when P(foreign) is at least this")
    g.add_argument("--min-methylome-difference", type=float, default=0.4,
                   help="a contaminant's 95%% credible interval for the methylated fraction of some motif group "
                        "must lie at least this far from its bin's level (0 = no effect-size requirement)")
    g.add_argument("--include-threshold", type=float, default=0.9,
                   help="include a contig into a bin when that bin's posterior is at least this")
    g.add_argument("--include-threshold-unmethylated", type=float, default=0.95,
                   help="include a contig into a bin with no detected methylation only at this posterior (such a bin matches "
                        "any contig whose own motifs are not in the motif list)")
    g.add_argument("--max-redundancy", type=float, default=0.3,
                   help="don't include a contig when at least this share of its k-mers is already in the bin "
                        "(1 = no redundancy check)")
    g.add_argument("--no-warnings", action="store_true",
                   help="don't measure placements against their new bin (contig_decisions.tsv then has no columns "
                        "coverage_fold, gc_z, kmer_distance_ratio, warnings, nor the context of flags and inclusions: "
                        "context_bin, coverage_ratio, gc_difference, host_motifs_*). Neither blocks anything")
    g.add_argument("--warn-coverage-fold", type=float, default=placement_warnings.COVERAGE_FOLD,
                   help="warn when a placed contig's coverage is at least this many times above or below its new "
                        "bin's length-weighted mean (default %(default)g)")
    g.add_argument("--warn-gc-z", type=float, default=placement_warnings.GC_Z,
                   help="warn when a placed contig's GC is more than this many standard deviations from 200 windows "
                        "of its length from the bin (default %(default)g)")
    g.add_argument("--warn-kmer-ratio", type=float, default=placement_warnings.KMER_RATIO,
                   help="warn when a placed contig's tetranucleotide distance to the bin is at least this multiple "
                        "of the 99th percentile of the bin's own windows (default %(default)g)")
    g.add_argument("--warn-max-window", type=int, default=composition.MAX_WINDOW,
                   help="longest window for the GC and k-mer warnings (bp, default %(default)d); a contig at least "
                        "twice this long is compared through its windows of this length")
    g.add_argument("--p-unknown", type=float, help="prior probability that an unbinned contig's genome has no bin "
                                                  "(default: estimated from the unbinned contigs)")

    g = r.add_argument_group("which contigs are judged")
    g.add_argument("--min-evidence", type=float, default=3.0,
                   help="a contig that would be kept (or left unbinned) gets status no_methylation_evidence when its "
                        "expected methylation evidence (log Bayes factor of its bin against the genome without a bin "
                        "that the posteriors use, divided by the temperature; unbinned contigs: in both directions) is "
                        "below this: its bin cannot be told from a genome without a bin, or it has too few sites. A "
                        "label only, not a sign of contamination: the contig stays in its bin (an unbinned one stays "
                        "unbinned). Flags, moves and inclusions are not affected")
    g.add_argument("--min-contig-coverage", type=float, default=10.0,
                   help="contigs whose coverage (median reads per motif site, in this sample) is below this get no "
                        "call (neither flagged nor included; status low_coverage); 0 decides all. Up to 0.12: 5")
    g.add_argument("--min-contig-length", type=int, default=5000,
                   help="contigs shorter than this (bp) get no call (status too_short); 0 decides all. Up to 0.12: 1000")
    g.add_argument("--estimate-min-coverage", type=float, default=None,
                   help="contigs the model learns from (calibration pieces, unbinned-genome prior, unknown share, "
                        "contamination rate) need at least this coverage (default: 5, or --min-contig-coverage if lower). "
                        "Contigs between this and --min-contig-coverage are used by the estimates but get no call")
    g.add_argument("--estimate-min-length", type=int, default=None,
                   help="the same for length (bp; default: 1000, or --min-contig-length if lower)")
    g.add_argument("--min-cov", type=int, default=1,
                   help="use a motif site only when it has at least this many reads (per site; not to be confused "
                        "with --min-contig-coverage, the median over a contig's sites)")

    g = r.add_argument_group("motifs")
    g.add_argument("--no-group-weights", action="store_true",
                   help="count every motif group fully, even variants of one methyltransferase (default: groups that can "
                        "share sites and are methylated in the same bins share one group's weight; see group_weights.tsv)")
    g.add_argument("--no-motif-noise-filter", action="store_true",
                   help="keep motif groups whose methylation is partial on many contigs of many bins (by default "
                        "they are dropped as caller noise; see motif_noise.tsv)")
    g.add_argument("--min-jaccard", type=float, default=0.9,
                   help="merge motifs whose site sets overlap this much (Jaccard); positions shared by motifs "
                        "of different groups go to the most specific group")
    g.add_argument("--noise-max-off-share", type=float, default=1.0,
                   help="call a motif group noise only when at most this share of the bins that measure it leave it "
                        "unmethylated (a real motif is off in most genomes, a caller leak in none; 1 = not used)")
    g.add_argument("--shared-sites", choices=["sample", "motif"], default="sample",
                   help="which group gets a position that motifs of several groups match: the group with the fewest "
                        "occurrences in the sampled sequence (sample), or the one whose motif is least frequent in "
                        "random sequence (motif; independent of the sample and the seed)")
    g.add_argument("--complement-pairs", choices=["sequence", "position", "separate"], default="sequence",
                   help="a motif and its reverse complement in the motif list: one two-strand site per occurrence, paired "
                        "by sequence (sequence), paired only when each has a single modified position (position), or "
                        "kept as two motifs with single-strand sites (separate)")
    g.add_argument("--strand-sites", choices=["sum", "split", "auto", "groups"], default="groups",
                   help="reads of the two strands at one occurrence of a palindrome or complement pair: summed into one "
                        "site unless the two strands' bases are sites of different motif groups, then one site per "
                        "strand (groups, the default: no half-sites); always summed (sum, the default up to 0.12.0; "
                        "reuses site caches built by those versions); kept as one site per strand (split); summed "
                        "unless the strands can differ: complement pairs, and occurrences where one strand is also a "
                        "site of another motif group (auto)")
    g.add_argument("--group-sample-mb", type=float, default=50,
                   help="Mb of sequence sampled to measure motif overlap for grouping")

    g = r.add_argument_group("long contigs")
    g.add_argument("--no-regional-model", action="store_true",
                   help="judge long binned contigs only as a whole (default: a contig that is partly its bin's and partly "
                        "foreign along its length is reported as mixed, with its foreign segments, instead of flagged)")
    g.add_argument("--chunk-size", type=int, default=50_000, help="binned contigs are split into chunks of this size (bp)")

    g = r.add_argument_group("model and calibration")
    g.add_argument("--variation", choices=["beta", "logit"], default="beta",
                   help="how a contig's methylated fraction varies around its bin's: Beta(tau) or "
                        "logit-normal(sigma); --tau then sets tau or sigma")
    g.add_argument("--tau", type=float, help="override the calibrated variation parameter: tau of --variation beta "
                                            "(larger = less variation) or sigma of --variation logit (default: calibrated)")
    g.add_argument("--temperature", type=float, help="override the calibrated temperature, the factor that divides all "
                                                    "log-likelihoods (default: calibrated)")
    g.add_argument("--allow-sharpening", action="store_true",
                   help="use a fitted temperature < 1 (default: clip at 1, never sharpen posteriors)")
    g.add_argument("--no-calibrate", action="store_true",
                   help="skip the calibration on pieces cut from the bins: probabilities are then uncalibrated "
                        "(temperature 1 and a fixed variation parameter unless --temperature / --tau are given)")
    g.add_argument("--frag-lengths", type=lambda s: tuple(int(x) for x in s.split(",")), default=DEFAULT_LENGTHS,
                   help="lengths (bp, comma-separated) of the pieces cut from binned contigs for calibration; at "
                        "least one binned contig must be as long as the shortest")
    g.add_argument("--frags-per-bin", type=int, default=30, help="cap on calibration fragments per bin and length")
    g.add_argument("--frag-budget", type=int, default=6000,
                   help="target number of calibration fragments, not a total: per bin and length, this divided by (bins x "
                        "lengths), rounded, at least 1 and at most --frags-per-bin; the total is above it with many bins "
                        "and below it with few bins or short bins")
    g.add_argument("--contam-eps", type=float, default=0.05,
                   help="prior share of foreign chunks in a bin, used to keep contaminants out of the bin profiles "
                        "(0 = no such down-weighting and no regional model; must be below 1)")
    g.add_argument("--grid-size", type=int, default=64,
                   help="number of grid points for the methylated fraction of a motif group (finer = slower)")
    g.add_argument("--seed", type=int, default=1,
                   help="random seed of the motif-grouping sample (part of the site-cache key) and, unless "
                        "--calibration-seed is given, of the calibration pieces; the same inputs and seeds give "
                        "the same outputs")
    g.add_argument("--calibration-seed", type=int, default=None,
                   help="random seed of the calibration pieces only (default: --seed); another value draws other "
                        "pieces and leaves the motif groups and the site cache as they are")

    g = r.add_argument_group("speed and extra output")
    g.add_argument("--workers", type=int, help="processes for the pileup and table passes (default: CPUs, max 16)")
    g.add_argument("--cache-dir", help="site cache (default: <out>/cache); reused when inputs are unchanged")
    g.add_argument("--temp-dir",
                   help="folder for the temporary files of the two large tables, on large samples (default: the "
                        "output folder; created if missing; about 12 GB on a 35,000-contig fecal sample, removed "
                        "when the run ends). Use a folder on disk, not in memory (tmpfs, /dev/shm)")
    g.add_argument("--tables-in-memory", action="store_true",
                   help="keep the contig tables in memory and the chunk tables' file in the page cache, as before "
                        "0.12, instead of writing them back to disk: no disk wait, but about 6 GB more memory on a "
                        "35,000-contig fecal sample; results are the same")
    g.add_argument("--motif-fit", action="store_true",
                   help="also write motif_fit.tsv: each contig's methylated fraction per motif group next to its bin's")

    g = r.add_argument_group("rule variants",
                             "alternative designs of single rules, not yet judged; every default is the behaviour of 0.10 "
                             "(the variants that lost were removed in 0.12)")
    g.add_argument("--regional-leave-out", choices=["contig", "chunk"], default="chunk",
                   help="bin profile the chunks of a long contig are compared with in the regional model: without the "
                        "whole contig (as for the contig's own score) or without the chunk only (0.10.x)")
    g.add_argument("--regional-withdraw", choices=["largest", "vs_foreign"], default="vs_foreign",
                   help="withdraw a flag as mixed when 'mixed' is the most probable of member / foreign / mixed, or "
                        "whenever it is more probable than 'foreign' (0.10.x)")
    g.add_argument("--regional-tempered", action="store_true", help="divide the regional chunk evidence by the temperature")
    g.add_argument("--gate-leave-out", choices=["contig", "none"], default="none",
                   help="methylome-difference gate against the bin's 95%% interval without the contig, or against the "
                        "level of the full bin profile (0.10.x)")
    g.add_argument("--gate-unweighted", action="store_true",
                   help="contig intervals of the methylome-difference gate from unweighted site likelihoods")
    g.add_argument("--eps-gated", action="store_true",
                   help="estimate the contamination rate only from contigs that pass the methylome-difference gate")
    g.add_argument("--unknown-prior", choices=["unbinned", "bins"], default="unbinned",
                   help="a genome without a bin carries each motif group at the frequency seen among the unbinned "
                        "contigs (default), or among the bins (`bins`: the default up to 0.12.0)")
    g.add_argument("--unknown-prior-strength", type=float, default=5.0,
                   help="with --unknown-prior unbinned: pseudo-contigs at the bins' frequency per motif group")
    g.add_argument("--two-state-warning", type=float, default=0.2,
                   help="warn about a bin when, in some motif group, the smaller of two methylation states among its "
                        "chunks holds at least this share, or its flagged contigs hold at least this share of the "
                        "bin (bin_evidence.tsv, column warning; reporting only, no decision depends on it)")
    g.add_argument("--redundancy-order", choices=["coverage", "probability", "independent", "sequential"],
                   default="coverage",
                   help="how the inclusion candidates of one bin are checked for redundancy: coverage (default) takes "
                        "them closest to the bin's coverage first, probability the most probable first; each accepted "
                        "one joins the bin before the next is compared, so overlapping unbinned copies of one region "
                        "are not all included. independent compares each candidate with the given bin only (the "
                        "behaviour up to 0.13.0). sequential = probability (its name up to 0.13.0)")
    g.add_argument("--siteless-bin-guard", action="store_true",
                   help="include nothing into a bin without a single motif site (such a bin has no profile; its "
                        "posterior is its prior share)")

    g = r.add_argument_group("calibration core",
                             "--relatives and --unknown-share default to option E (community only, unknown share at T = 1, "
                             "since 0.12); --temperature-law and --evidence-temperature are experimental and default to "
                             "the behaviour of 0.11.1")
    g.add_argument("--unknown-share", choices=["deployed", "t1"], default=None,
                   help="the share of unbinned contigs from genomes without a bin: estimated at T = 1 and used with the "
                        "untempered bin prior (t1, the default since 0.12), or at the calibrated temperature (deployed, "
                        "0.11; it then rises with the temperature; the default with --relatives switch)")
    g.add_argument("--temperature-law", choices=["grid", "sites"], default="grid",
                   help="one temperature from a grid (grid), or a temperature that grows smoothly with a contig's number "
                        "of motif sites, log T = a + b log(sites / 1000) with b in [0, 1] and T >= 1.082 (sites)")
    g.add_argument("--evidence-temperature", choices=["median", "contig"], default="median",
                   help="temperature of the methylation-evidence cut-off (--min-evidence): the median over contigs, or each "
                        "contig's own (only differs with --temperature-law sites)")
    # 'switch' (the unknown-model switch of 0.11.1) is accepted but not listed: deprecated, kept for ablation only
    g.add_argument("--relatives", choices=["community-only", "switch"], default=None,
                   metavar="{community-only}",
                   help="model of genomes without a bin: community only on every run, the relatives test reported as "
                        "a number (community-only, the default since 0.12; params.json relatives_statistic)")

    rr = sub.add_parser("rerun", formatter_class=_Help,
                        help="repeat a run from its params.json: the same inputs (recorded paths) and options, into "
                             "a new output folder",
                        description="Repeat the run that a params.json records: the same input files and every option "
                                    "as given, seeds included. The log warns when an input file, the version or the "
                                    "commit differs from the record.")
    rr.add_argument("--params", required=True, help="params.json of the run to repeat")
    rr.add_argument("--out", required=True, help="output folder of the rerun")
    rr.add_argument("--workers", type=int, help="processes (default: as recorded; decisions do not depend on it)")
    rr.add_argument("--cache-dir", help="site cache (default: the recorded run's cache)")
    rr.add_argument("--temp-dir", help="folder of the temporary table files (default: as recorded; the new output "
                                       "folder if the run used its own)")

    c = sub.add_parser("cache", help="site cache: check whether a run would reuse it, or upgrade an old one",
                       formatter_class=_Help)
    csub = c.add_subparsers(dest="cache_cmd", required=True)
    ck = csub.add_parser("check", formatter_class=_Help,
                         help="say whether a run with these inputs would reuse the cache ('reused') or rebuild it "
                              "('would rebuild'), without reading the pileup beyond a few fingerprint blocks",
                         description="Exit status 0 when the cache would be reused, 1 when it would be rebuilt.")
    up = csub.add_parser("upgrade", formatter_class=_Help,
                         help="add the content fingerprints to a cache written before 0.12 (format 1), reading a "
                              "few blocks of the assembly and the pileup")
    for p in (ck, up):
        p.add_argument("--cache-dir", required=True, help="the site cache directory")
        p.add_argument("--assembly", required=True, help="assembly FASTA, as given to the run")
        p.add_argument("--pileup", required=True, help="pileup, as given to the run")
    ck.add_argument("--motifs", required=True, help="motif table, as given to the run")
    ck.add_argument("--seed", type=int, default=1, help="--seed of the run (the motif-grouping sample)")
    ck.add_argument("--group-sample-mb", type=float, default=50.0, help="--group-sample-mb of the run")
    ck.add_argument("--min-jaccard", type=float, default=0.9, help="--min-jaccard of the run")
    ck.add_argument("--shared-sites", choices=["sample", "motif"], default="sample", help="--shared-sites of the run")
    ck.add_argument("--complement-pairs", choices=["sequence", "position", "separate"], default="sequence",
                    help="--complement-pairs of the run")
    ck.add_argument("--strand-sites", choices=["sum", "split", "auto", "groups"], default="groups", help="--strand-sites of the run")
    return ap


def _cache_command(a) -> int:
    from . import sitecache
    from .pipeline import check_cache
    if a.cache_cmd == "upgrade":
        msg = sitecache.upgrade(a.cache_dir, {"assembly": a.assembly, "pileup": a.pileup})
        print(msg)
        return 0 if not msg.startswith("not upgraded") else 1
    ok, why = check_cache(a.cache_dir, a.assembly, a.pileup, a.motifs, seed=a.seed,
                          group_sample_bp=a.group_sample_mb * 1e6, min_jaccard=a.min_jaccard,
                          shared_sites=a.shared_sites, complement_pairs=a.complement_pairs, strand_sites=a.strand_sites)
    print(f"{'reused' if ok else 'would rebuild'}: {why}")
    return 0 if ok else 1


def main(argv=None):
    a = build_parser().parse_args(argv)
    if a.cmd == "cache":
        from .io import InputError
        try:
            code = _cache_command(a)
        except InputError as e:
            print(f"epirefine: error: {e}", file=sys.stderr)
            sys.exit(2)
        if code:
            sys.exit(code)
        return
    if a.cmd in ("run", "rerun"):
        from . import pipeline
        from .io import InputError
        from .runinfo import log
        try:
            if a.cmd == "rerun":
                import json
                from pathlib import Path
                from .runinfo import rerun_arguments
                try:
                    params = json.loads(Path(a.params).read_text())
                except (OSError, ValueError) as e:
                    raise InputError(f"cannot read {a.params}: {e}") from None
                pipeline.run(**rerun_arguments(params, a.out, workers=a.workers, cache_dir=a.cache_dir,
                                               temp_dir=a.temp_dir))
                return
            pipeline.run(
                a.assembly, a.pileup, a.contig_bin, a.motifs, a.out, min_cov=a.min_cov, chunk_size=a.chunk_size,
                grid_size=a.grid_size, p_unknown=a.p_unknown, contamination_threshold=a.contamination_threshold,
                include_threshold=a.include_threshold, min_methylome_difference=a.min_methylome_difference,
                max_redundancy=a.max_redundancy, min_evidence=a.min_evidence, min_contig_coverage=a.min_contig_coverage,
                min_contig_length=a.min_contig_length, estimate_min_coverage=a.estimate_min_coverage,
                estimate_min_length=a.estimate_min_length, motif_noise_filter=not a.no_motif_noise_filter,
                group_weights=not a.no_group_weights, regional_model=not a.no_regional_model,
                include_threshold_unmethylated=a.include_threshold_unmethylated, do_calibrate=not a.no_calibrate,
                frag_lengths=a.frag_lengths, frags_per_bin=a.frags_per_bin, frag_budget=a.frag_budget, tau=a.tau,
                temperature=a.temperature, contam_eps=a.contam_eps, allow_sharpening=a.allow_sharpening,
                min_jaccard=a.min_jaccard, variation=a.variation, group_sample_bp=a.group_sample_mb * 1e6,
                workers=a.workers, cache_dir=a.cache_dir, write_motif_fit=a.motif_fit, seed=a.seed,
                calibration_seed=a.calibration_seed, shared_sites=a.shared_sites,
                complement_pairs=a.complement_pairs, strand_sites=a.strand_sites,
                noise_max_off_share=a.noise_max_off_share,
                two_state_warning=a.two_state_warning, siteless_bin_guard=a.siteless_bin_guard,
                regional_leave_out=a.regional_leave_out,
                regional_withdraw=a.regional_withdraw, regional_tempered=a.regional_tempered,
                gate_leave_out=a.gate_leave_out, gate_unweighted=a.gate_unweighted, eps_gated=a.eps_gated,
                redundancy_order=a.redundancy_order, unknown_prior=a.unknown_prior,
                unknown_prior_strength=a.unknown_prior_strength, unknown_share=a.unknown_share,
                temperature_law=a.temperature_law, evidence_temperature=a.evidence_temperature, relatives=a.relatives,
                temp_dir=a.temp_dir, tables_in_memory=a.tables_in_memory, placement_warnings=not a.no_warnings,
                warn_coverage_fold=a.warn_coverage_fold, warn_gc_z=a.warn_gc_z, warn_kmer_ratio=a.warn_kmer_ratio,
                warn_max_window=a.warn_max_window)
        except InputError as e:
            # a problem with the inputs or options: the message says what; no traceback needed
            log(f"ERROR: {e}")
            print(f"epirefine: error: {e}", file=sys.stderr)
            sys.exit(2)
        except Exception as e:
            # progress goes to standard output; the traceback follows it there, so that a captured log holds
            # the error, and standard error gets one line
            sys.stdout.flush()
            log("ERROR: the run failed:\n" + traceback.format_exc().rstrip())
            print(f"epirefine: error: {type(e).__name__}: {e} (traceback in the log on standard output)", file=sys.stderr)
            sys.exit(1)


if __name__ == "__main__":
    main()
