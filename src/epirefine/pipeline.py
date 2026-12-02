"""End-to-end run: motif groups -> site cache -> caller model -> robust bin profiles -> calibration
-> scoring every contig -> contamination and inclusion decisions.

Data flow at scale: motif groups are found on a random sample of the sequence; one parallel pass
over the pileup writes a compact site cache (sites.extract_sites); a second parallel pass turns it
into per-unit likelihood tables (sites.unit_tables). Nothing proportional to assembly size x
number of motifs is held in memory.
"""
from __future__ import annotations

import json
from types import SimpleNamespace
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl

from . import io as pio
from . import runinfo
from .calibrate import (DEFAULT_LENGTHS, DEFAULT_SIGMAS, DEFAULT_TAUS, ContigScores, CoreOptions, SitesLaw,
                        calibrate, calibrate_decisions, contig_chunks, fragment_chunks,
                        calibration_check, calibration_guard, calibration_guard_law, fragments_per_bin, select_fragments)
from .detection import detection_table, fit_detection_by_bin
from .grid import Grid
from .assignability import contig_evidence
from .model import (LOO_BATCH, LOO_THREADS_MIN, FittedModel, _cores, _n_threads, log_bins, posterior,
                    unbinned_state_frequencies, unknown_score)
from .motifs import (build_records, describe_groups, group_motifs, noisy_groups, redundancy_weights,
                     specificity_ranks)
from .redundancy import candidate_ranks, inclusion_redundancy_detail, normalise_order
from . import composition, placement_warnings as pwarn
from .refine import bin_evidence_table, flagged_share_per_bin, regional_pattern, withdraw_as_mixed, write_outputs
from .sites import EncodedAssembly, RowFile, drop_pages, table_file_error, extract_sites, same_pairs, unit_tables
from . import sitecache



def _log(msg):
    runinfo.log(msg)  # elapsed time since the start of the run, peak memory so far, message


def _write(df: pl.DataFrame, path, precision=4):
    df.write_csv(path, separator="\t", float_precision=precision)


def _sample_names(lengths: dict[str, int], names, sample_bp: float, rng) -> list[str]:
    """Random contigs up to sample_bp of sequence (all of them for small assemblies), in sampling order."""
    names = list(names)
    if sum(lengths[c] for c in names) <= sample_bp:
        return names
    out, acc = [], 0
    for i in rng.permutation(len(names)):
        c = names[i]
        out.append(c); acc += lengths[c]
        if acc >= sample_bp:
            break
    return out


def _grouping_draws(lengths: dict[str, int], names, sample_bp: float) -> bool:
    """Whether _sample_names draws from its generator (the sequence exceeds the sample size)."""
    return sum(lengths[c] for c in names) > sample_bp


def _calibration_rng(calibration_seed: int, n_names: int, grouping_draws: bool) -> np.random.Generator:
    """The generator of the calibration pieces, apart from the one of the motif-grouping sample, so that a new
    calibration seed leaves the grouping, and with it the site cache, as it was.

    Up to 0.11.1 one generator, seeded with --seed, drew first the grouping sample (a permutation of the contigs,
    only when the sequence exceeds --group-sample-mb) and then the pieces. This generator starts from
    calibration_seed and repeats that permutation draw when the grouping sample draws one (it costs one
    permutation of the contig list), so with calibration_seed equal to --seed (the default) the pieces are exactly
    those of 0.11.1, and the stored results of 0.11.1 stay valid."""
    rng = np.random.default_rng(calibration_seed)
    if grouping_draws:
        rng.permutation(n_names)
    return rng


def _manifest(**kw) -> dict:
    out = {}
    for k, v in kw.items():
        if isinstance(v, (str, Path)) and Path(v).exists():
            st = Path(v).stat()
            v = [str(Path(v).resolve()), st.st_size, int(st.st_mtime)]
        out[k] = v
    return json.loads(json.dumps(out, default=str))


def _cached_assembly(cache: Path, assembly):
    """The encoded assembly of a site cache that was written from this very file (the path, size and modification
    time its manifest holds), or None. With it, contig lengths and the motif-grouping sample are taken from the
    cache: reading the FASTA for them is two passes over the file (2.6 GB for ZymoFecal: 12 s each when the file
    is in memory, 160 s from a cold disk), and the encoding holds the same names, lengths and bases."""
    try:
        cached = json.loads((cache / "manifest.json").read_text())
        if cached["inputs"].get("assembly") != _manifest(assembly=assembly)["assembly"]:
            return None
        fp = cached.get("fingerprints", {}).get("assembly")
        if fp is not None and sitecache.fingerprint(assembly) != fp:
            return None
        return EncodedAssembly(cache / "asm")
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _motif_groups(sample: dict[str, str], motifs, min_jaccard, complement_pairs, shared_sites, cached_group_of=None):
    """Motif groups from the records of the sample: group of each motif, the motifs' record counts in the sample
    (which group gets a shared site under --shared-sites sample) and, under --shared-sites motif, the group order
    by expected frequency. A cached grouping that is the same partition keeps its labels (its cache stays valid)."""
    records = build_records(sample, motifs, pairing=complement_pairs)
    group_of = group_motifs(records, motifs, min_jaccard, pairing=complement_pairs)
    rank_d = dict(records.group_by("motif").len().iter_rows())
    motif_rank = [int(rank_d.get(i, 0)) for i in range(len(motifs))]
    del records
    if shared_sites not in ("sample", "motif"):
        raise ValueError(f"shared_sites must be 'sample' or 'motif', not {shared_sites!r}")
    if cached_group_of and _same_partition(cached_group_of, group_of):
        group_of = cached_group_of
    group_rank = None
    if shared_sites == "motif":
        motif_rank, group_rank = specificity_ranks(motifs, group_of)
    return group_of, motif_rank, group_rank


def _site_cache_key(assembly, pileup, motifs, group_of, motif_rank, group_rank, n_relevant, complement_pairs,
                    strand_sites) -> dict:
    """The `inputs` of the site-cache manifest: what decides which sites the cache holds."""
    man = _manifest(assembly=assembly, pileup=pileup, motifs=[m.key for m in motifs], group_of=group_of,
                    motif_rank=motif_rank, relevant=n_relevant, shared_sites="most_specific_group")
    if group_rank is not None:  # (keys are added only for non-default rules, so existing caches stay valid)
        man.update(shared_sites="motif_frequency", group_rank=group_rank)
    if not same_pairs(motifs, complement_pairs):  # a rule that pairs this motif list as "sequence" does gives the same sites
        man.update(complement_pairs=complement_pairs)
    if strand_sites != "sum":
        man.update(strand_sites=strand_sites + ("+half" if strand_sites in ("auto", "groups") else ""))
    return man


def check_cache(cache_dir, assembly, pileup, motifs_path, seed=1, group_sample_bp=50e6, min_jaccard=0.9,
                shared_sites="sample", complement_pairs="sequence", strand_sites="groups", log=None) -> tuple[bool, str]:
    """Would a run with these inputs and options reuse the site cache in cache_dir? (True, why) or (False, why).
    Does what a run does up to the cache, without the pass over the pileup: reads the motif table, the contig
    names and the grouping sample (from the cache's encoded assembly when it was built from this assembly, else
    from the FASTA), groups the motifs, and compares the key and the fingerprints (a few blocks of the assembly
    and the pileup). Holds the cache's shared lock while it reads; writes nothing but the lock file."""
    log = log or (lambda m: None)
    cache = Path(cache_dir)
    if sitecache.read_manifest(cache) is None:
        return False, "no site cache (no readable manifest)"
    with sitecache.CacheLock(cache, log=log) as lock:
        lock.shared()
        cached = sitecache.read_manifest(cache)
        motifs = pio.read_motifs(motifs_path, log=log)
        asm_cached = _cached_assembly(cache, assembly)
        lengths = (dict(zip(asm_cached.names, asm_cached.lengths.tolist())) if asm_cached is not None
                   else pio.fasta_lengths(assembly))
        relevant = sorted(lengths)  # every contig is a target, so the relevant set is the whole assembly
        names = _sample_names(lengths, relevant, group_sample_bp, np.random.default_rng(seed))
        sample = _decoded(asm_cached, names) if asm_cached is not None else pio.fasta_subset(assembly, names)
        group_of, motif_rank, group_rank = _motif_groups(sample, motifs, min_jaccard, complement_pairs, shared_sites,
                                                         (cached or {}).get("inputs", {}).get("group_of"))
        key = _site_cache_key(assembly, pileup, motifs, group_of, motif_rank, group_rank, len(relevant),
                              complement_pairs, strand_sites)
        return sitecache.status(cache, key, {"assembly": assembly, "pileup": pileup})


_HELD_LOCKS: list = []  # site-cache locks of the run in progress; released when run() returns or fails
_OPEN_TABLES: list = []  # tables on disk (sites.RowFile) of the run in progress; closed (removed) when it returns or fails


def _releases_cache_locks(f):
    import functools

    @functools.wraps(f)
    def wrapped(*args, **kwargs):
        try:
            return f(*args, **kwargs)
        finally:
            while _OPEN_TABLES:  # (a library caller that keeps the traceback would otherwise keep the file)
                _OPEN_TABLES.pop().close()
            while _HELD_LOCKS:
                _HELD_LOCKS.pop().release()
    return wrapped


def _prefetch_cache(cache: Path):
    """Read the site-cache parts of a manifest in a background thread, so that they are in the page cache when the
    first pass over them (the motif noise filter) starts: on ZymoFecal that pass took 27 s from a cold disk and 10 s
    from memory, and motif grouping before it leaves the disk idle for 15-40 s. Only reads (nothing is kept by this
    process), and only when the parts fit in half the available memory. Returns the thread or None."""
    import threading
    try:
        files = [cache / "sites" / Path(f).name for f in json.loads((cache / "manifest.json").read_text())["parts"]]
        size = sum(f.stat().st_size for f in files)
        with open("/proc/meminfo") as fh:
            avail = next(int(ln.split()[1]) * 1024 for ln in fh if ln.startswith("MemAvailable:"))
    except (OSError, ValueError, KeyError, TypeError, StopIteration):
        return None
    if size > avail // 2:
        return None

    def read():
        buf = bytearray(1 << 24)
        for f in files:
            try:
                with open(f, "rb", buffering=0) as fh:
                    while fh.readinto(buf):
                        pass
            except OSError:
                pass
    th = threading.Thread(target=read, daemon=True)
    th.start()
    return th


_LETTERS = np.frombuffer(b"ACGTN", np.uint8)


def _decoded(asm, names) -> dict[str, str]:
    """Sequences of the named contigs from the encoded assembly (anything but A, C, G, T reads N, which is what
    the motif scan makes of it)."""
    return {c: _LETTERS[asm.seq(asm.index[c])].tobytes().decode("ascii") for c in names}


def _same_partition(a, b) -> bool:
    """Same grouping of motifs, whatever the group numbers."""
    if len(a) != len(b):
        return False
    fa, fb = {}, {}
    return [fa.setdefault(x, len(fa)) for x in a] == [fb.setdefault(x, len(fb)) for x in b]


def contig_coverage(parts: list[str]) -> dict[int, float]:
    """Median reads per motif site of every contig in the site-cache parts: {contig id: median}.

    With --strand-sites auto or groups some occurrences are stored as two single-strand sites (column half); their
    reads are doubled (n * (1 + half)), so that the coverage of a contig does not depend on how many of its sites
    were cut. The parts are read one at a time (all parts at once held about 26 bytes per site: the run's peak on
    the largest samples). Most contigs lie in one part; the sites of a contig split across parts are collected and
    its median taken over all of them at the end: the same median (the same values, and a median does not depend
    on their order).
    """
    has_half = "half" in pl.scan_parquet(parts[0]).collect_schema().names() if parts else False
    n_site = pl.col("n") * (1 + pl.col("half")) if has_half else pl.col("n")
    cols = ["contig", "n", "half"] if has_half else ["contig", "n"]
    seen: dict[int, int] = {}
    for f in parts:
        for c in pl.read_parquet(f, columns=["contig"])["contig"].unique().to_list():
            seen[c] = seen.get(c, 0) + 1
    split = pl.DataFrame({"contig": sorted(c for c, k in seen.items() if k > 1)}, schema={"contig": pl.Int32})
    cov: dict[int, float] = {}
    held = []
    for f in parts:
        d = pl.read_parquet(f, columns=cols).select("contig", n_site.alias("v"))
        if split.height:
            held.append(d.join(split, on="contig", how="semi"))
            d = d.join(split, on="contig", how="anti")
        cov.update(d.group_by("contig").agg(pl.col("v").median()).iter_rows())
    if held:
        cov.update(pl.concat(held).group_by("contig").agg(pl.col("v").median()).iter_rows())
    return cov


def _batched_summary(grid, logp_fn, n, batch=2000):
    """grid.summarize over units in batches; logp_fn(slice) -> log densities [b, M, G].

    A batch is at most `batch` units and at most 200,000 (unit, group) cells (about five float64
    [b, M, G] arrays are alive at once: 4.7 GB for 913 groups at 2000 units)."""
    if n:
        batch = min(batch, max(1, 200_000 // logp_fn(slice(0, 1)).shape[1]))
    # every unit is summarised from its own row, so the batches run on threads, each a share of `batch` (together
    # they hold what one batch held); it was one thread's pass over the tables of all contigs
    threads = _n_threads()
    step = max(1, batch // threads)
    slices = [slice(s, s + step) for s in range(0, n, step)]
    if threads <= 1 or len(slices) <= 1:
        parts = [grid.summarize(logp_fn(sl)) for sl in slices]
    else:
        with ThreadPoolExecutor(threads) as ex:
            parts = list(ex.map(lambda sl: grid.summarize(logp_fn(sl)), slices))
    return [np.concatenate([p[i] for p in parts]) for i in range(4)]


# The two contig gates (0.13; user ruling of 2026-11-26: calls only for contigs of at least 5 kb and 10x). Calls:
# --min-contig-coverage, --min-contig-length. Estimates (what the model learns from): --estimate-min-coverage,
# --estimate-min-length, by default the gate of 0.12 (5x, 1 kb), never above the call gate unless given.
CALL_MIN_COVERAGE, CALL_MIN_LENGTH = 10.0, 5000
ESTIMATE_MIN_COVERAGE, ESTIMATE_MIN_LENGTH = 5.0, 1000


def estimate_gates(min_contig_coverage, min_contig_length, estimate_min_coverage=None, estimate_min_length=None):
    """The estimate gate used: as given, else the gate of 0.12 (5x, 1 kb) or the call gate if that is lower (so that
    `--min-contig-coverage 0` still judges, and learns from, every contig, as before)."""
    cov = min(ESTIMATE_MIN_COVERAGE, min_contig_coverage) if estimate_min_coverage is None else estimate_min_coverage
    length = min(ESTIMATE_MIN_LENGTH, min_contig_length) if estimate_min_length is None else estimate_min_length
    return float(cov), int(length)


SPILL_MIN_BYTES = 256 << 20  # tables from this size on are moved to a temporary file once only rows of them are read


class _SpillWriteback:
    """Writes a spilled table's file back to disk and drops its pages from the page cache (charged to the run's
    memory too) in a background thread: on the main thread this sync cost about 40 s on ZymoFecal (5.5 GB at
    about 130 MB/s), inside the robust-profile stage. check() waits for it and stops the run with TableFileError
    if it failed: after a failed write-back the file can no longer be trusted, so it is not read."""

    def __init__(self, fh, directory, nbytes):
        import threading
        self.fh, self.directory, self.nbytes, self.error = fh, directory, nbytes, None
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        try:
            drop_pages(self.fh.fileno())
        except Exception as e:  # any error, so that check() cannot pass after a failure
            self.error = e

    def check(self) -> None:
        self._thread.join()
        if self.error is not None:
            raise table_file_error("chunk tables'", self.directory, self.nbytes, self.error)

    def failed(self) -> BaseException | None:
        """The write-back's error, once it has ended (for a file that was never read: the outputs stand)."""
        self._thread.join()
        return self.error


def _spill(a: np.ndarray, directory, writebacks: list | None = None, keep_pages: bool = False) -> np.ndarray:
    """a as a read-only memory map of an unlinked temporary file in `directory` (the same values; its memory is freed
    when the caller drops its last reference to the array), or a itself when it is small or the file cannot be written.
    The file is written back and its pages dropped: here, or with `writebacks` given in the background (the
    _SpillWriteback is appended to it; call its check() before reading the map). keep_pages (--tables-in-memory):
    neither, the file's pages stay in the page cache as before 0.12."""
    if a.nbytes < SPILL_MIN_BYTES:
        return a
    import tempfile
    try:
        fh = tempfile.TemporaryFile(dir=directory)
        a.tofile(fh)
        fh.flush()
        if writebacks is None and not keep_pages:
            drop_pages(fh.fileno())  # written out and dropped: the page cache is charged to the run's memory too
        m = np.memmap(fh, dtype=a.dtype, mode="r", shape=a.shape)
    except OSError:
        return a
    if writebacks is not None and not keep_pages:
        writebacks.append(_SpillWriteback(fh, directory, a.nbytes))
    return m


_MEMORY_FILE_SYSTEMS = ("tmpfs", "ramfs")


def memory_file_system(path) -> str | None:
    """The type of the file system that holds `path` when it keeps its files in memory (tmpfs, ramfs; /dev/shm and
    often an HPC job's $TMPDIR), else None (also where /proc/self/mounts cannot be read). There the pages of the
    temporary tables cannot be dropped: they take memory instead of disk."""
    try:
        target = os.path.realpath(path)
        best, kind = "", None
        with open("/proc/self/mounts") as f:
            for line in f:
                fields = line.split()
                if len(fields) < 3:
                    continue
                mnt = fields[1].replace("\\040", " ")
                if (target == mnt or target.startswith(mnt.rstrip("/") + "/")) and len(mnt) >= len(best):
                    best, kind = mnt, fields[2]
    except OSError:
        return None
    return kind if kind in _MEMORY_FILE_SYSTEMS else None


def temp_dir_for(temp_dir, out: Path) -> Path:
    """The folder of the temporary table files: --temp-dir (created if missing) or the output folder. A folder in
    which no file can be made stops the run here, with one line, instead of after the hours of the pileup pass."""
    from .io import InputError
    if temp_dir is None:
        return out
    tmp = Path(temp_dir)
    import tempfile
    try:
        tmp.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryFile(dir=tmp):
            pass
    except OSError as e:
        raise InputError(f"--temp-dir {tmp}: cannot write a file there ({e.strerror or e})") from None
    return tmp



def resolve_unknown_model(relatives, unknown_share, do_calibrate=True, log=print) -> tuple[str, str]:
    """The unknown model and unknown-share estimate a run uses (pipeline.run's relatives / unknown_share; None = the
    default). Default since 0.12 (option E, D63): 'community-only' with the share at T = 1. The removed switch
    ('switch', deprecated) stays for ablation: it reproduces 0.11.1, and its share default is 'deployed'. A run
    without calibration (no fit to force to community only) gets 'switch' when relatives is not given."""
    if relatives is None:
        relatives = "community-only"
        if not do_calibrate:
            relatives = "switch"
            log("unknown model: the unknown-model switch of 0.11.1 (--relatives switch) is used, because "
                "no calibration needs it")
    elif relatives == "switch":
        log("WARNING: --relatives switch is deprecated (ablation only): it restores the unknown-model switch of "
            "0.11.1, which flips under resampling of the calibration (D63)")
    if unknown_share is None:
        unknown_share = "t1" if relatives == "community-only" else "deployed"
    return relatives, unknown_share


def _kernels_scope(f):
    """Runs f and ends the run's kernels decision afterwards (epirefine._rs.end_run), also when the run fails, so
    that a later run or call in this process decides afresh. A run that fails after writing its params.json gets
    there the kernel counts so far, `finished: false` and the error (runinfo.record_failure)."""
    import functools
    import inspect
    import time
    sig = inspect.signature(f)

    @functools.wraps(f)
    def wrapped(*args, **kwargs):
        from . import _rs
        t0 = time.time()
        try:
            return f(*args, **kwargs)
        except BaseException as e:
            try:
                params = Path(sig.bind(*args, **kwargs).arguments["out"]) / "params.json"
                if params.is_file() and params.stat().st_mtime >= t0:  # written by this run, not an older one
                    runinfo.record_failure(params, e)
            except Exception:  # noqa: BLE001  (the run's own error is the one to report)
                pass
            raise
        finally:
            _rs.end_run()
    return wrapped


@_kernels_scope
@_releases_cache_locks
def run(assembly, pileup, contig_bin, motifs_path, out, min_cov=1, chunk_size=50_000, grid_size=64,
        p_unknown=None, contamination_threshold=0.5, include_threshold=0.9, min_methylome_difference=0.4,
        max_redundancy=0.3, min_evidence=3.0, min_contig_coverage=CALL_MIN_COVERAGE, min_contig_length=CALL_MIN_LENGTH,
        estimate_min_coverage=None, estimate_min_length=None, motif_noise_filter=True, group_weights=True, include_threshold_unmethylated=0.95, regional_model=True, do_calibrate=True, frag_lengths=DEFAULT_LENGTHS, frags_per_bin=30, frag_budget=6000,
        tau=None, temperature=None, contam_eps=0.05, allow_sharpening=False, min_jaccard=0.9,
        variation="beta", group_sample_bp=50e6, workers=None, cache_dir=None, write_motif_fit=False, seed=1,
        shared_sites="sample", complement_pairs="sequence", strand_sites="groups", noise_max_off_share=1.0,
        regional_leave_out="chunk", regional_withdraw="vs_foreign",
        regional_tempered=False, gate_leave_out="none", gate_unweighted=False, eps_gated=False,
        redundancy_order="coverage", two_state_warning=0.2,
        unknown_prior="unbinned", unknown_prior_strength=5.0, siteless_bin_guard=False, unknown_share=None,
        temperature_law="grid", evidence_temperature="median", relatives=None, calibration_seed=None,
        temp_dir=None, tables_in_memory=False, placement_warnings=True,
        warn_coverage_fold=pwarn.COVERAGE_FOLD, warn_gc_z=pwarn.GC_Z, warn_kmer_ratio=pwarn.KMER_RATIO,
        warn_max_window=composition.MAX_WINDOW):
    """The calibration is that of 0.10 with the relatives test resampled over bins (0.11.1); the options that
    lost were removed in 0.12 (U12, D63: the calibration feature list, rejected rule variants and WP3 designs;
    see CHANGELOG).

    The unknown model (option E of question U13, the default since 0.12): relatives None = 'community-only' (the
    unknown-model switch of 0.11 removed: contigs from genomes without a bin are modelled as random community draws
    on every run; the relatives test is reported as a number, params.json relatives_statistic) and unknown_share
    None = 't1' (the share of unbinned contigs from genomes without a bin estimated at T = 1). The methylation-evidence
    check uses the temperature of that community-only fit. A run without calibration falls back to relatives
    'switch' when relatives is not given. relatives 'switch' (deprecated; ablation only) is the path of 0.11.1; with
    it unknown_share None = 'deployed', so '--relatives switch' alone reproduces 0.11.1. The values used are recorded
    in params.json.

    unknown_share: 'deployed' (the EM at the deployed temperature) or 't1' (the EM at T = 1, the decisions with that
    share and the untempered bin prior). temperature_law: 'grid' (one temperature) or 'sites' (log T linear in
    log(sites), refitted under the chosen unknown model). evidence_temperature: 'median' or 'contig' (each contig's own
    temperature in the methylation-evidence cut-off). relatives: 'community-only' or 'switch' (one unknown model for
    all bins, chosen by the 2-SE rule). See calibrate.calibrate_decisions.
    seed: the motif-grouping sample (and the calibration pieces unless calibration_seed is given);
    calibration_seed: the calibration pieces only (default: seed). Each random step has its own generator.

    temp_dir: folder of the temporary files of the large tables (default: out); tables_in_memory: keep the contig
    tables in memory and the chunk tables' file in the page cache, as before 0.12 (about 6 GiB more memory on a
    ZymoFecal-size sample). Neither changes a result.

    Two gates (since 0.13). min_contig_coverage and min_contig_length (10x, 5 kb) decide which contigs may get a
    call; the others get status low_coverage or too_short. estimate_min_coverage and estimate_min_length (None = the
    smaller of 5x and min_contig_coverage, of 1 kb and min_contig_length) decide which contigs the estimates learn
    from: the calibration pieces (binned contigs at the coverage gate), the unbinned-genome prior, the unknown share,
    the contamination rate and the weights of the regional model. Up to 0.12 one gate (5x, 1 kb) did both; raising
    the call gate alone leaves everything the model learns unchanged. A contig gets a call only when it passes both
    gates. Coverage is the same measure in both: the contig's median reads per motif site in this sample.

    placement_warnings (on by default; blocks nothing): for every placement (inclusion or move) the contig's
    coverage fold, GC z-score and tetranucleotide distance ratio against the bin it is placed into
    (contig_decisions.tsv columns coverage_fold, gc_z, kmer_distance_ratio), and the column warnings listing those
    beyond warn_coverage_fold (either way), warn_gc_z and warn_kmer_ratio (placement_warnings.py). warn_max_window:
    a contig at least twice this long is compared through its windows of this length (composition.py). Off: the
    decision table is that of a run without the warnings, byte for byte."""
    args = dict(locals())  # first statement: the options as given
    runinfo.begin(args, _log)  # first log lines (version, command, inputs) and option ranges, before any work
    # the inputs are checked before anything is read or written: a missing file or a wrong table must not
    # cost the minutes (hours on a large sample) it takes to reach the place where it is used
    runinfo.check_inputs(args)
    if placement_warnings:
        if warn_max_window < 1000:
            raise pio.InputError(f"--warn-max-window must be at least 1000, got {warn_max_window}")
        if not warn_coverage_fold > 1:
            raise pio.InputError(f"--warn-coverage-fold must be above 1, got {warn_coverage_fold}")
        if not warn_gc_z > 0 or not warn_kmer_ratio > 0:
            raise pio.InputError(f"--warn-gc-z and --warn-kmer-ratio must be positive, got {warn_gc_z}, "
                                 f"{warn_kmer_ratio}")
    provenance = runinfo.provenance(args)
    est_cov, est_len = estimate_gates(min_contig_coverage, min_contig_length, estimate_min_coverage, estimate_min_length)
    provenance.update(estimate_gate_used=[est_cov, est_len])
    relatives, unknown_share = resolve_unknown_model(relatives, unknown_share, do_calibrate=do_calibrate, log=_log)
    provenance.update(relatives=relatives, unknown_share=unknown_share)   # the values used (rerun repeats them)
    core = CoreOptions(unknown_share=unknown_share, temperature_law=temperature_law,
                       evidence_temperature=evidence_temperature, relatives=relatives)
    if not core.decisions_default and not do_calibrate:
        raise ValueError("--unknown-share, --temperature-law, --evidence-temperature and --relatives community-only "
                         "need the calibration")
    out = Path(out)
    (out / "calibration").mkdir(parents=True, exist_ok=True)
    runinfo.write_params(out / "params.json", provenance)  # a run that does not finish leaves its settings
    tmp = temp_dir_for(temp_dir, out)
    tmp_fs = None if tables_in_memory else memory_file_system(tmp)

    def tables_on_tmpfs():  # once, when the first table goes to a file there
        nonlocal tmp_fs
        if tmp_fs:
            _log(f"WARNING: the temporary table files in {tmp} are on {tmp_fs}, a file system in memory: they take "
                 f"memory instead of disk there (on large samples up to twice the tables' size). Give --temp-dir a "
                 f"folder on disk, or use --tables-in-memory")
            tmp_fs = None
    if calibration_seed is None:
        calibration_seed = seed
    group_rng = np.random.default_rng(seed)
    cache = Path(cache_dir) if cache_dir else out / "cache"

    # the assembly is streamed (lengths, then the motif-grouping sample, then the encoded copy on disk): held
    # whole as Python strings it took about three times its size, 53 GB for an 18.9 GB soil assembly
    motifs = pio.read_motifs(motifs_path, log=_log)
    cb_given = pio.read_contig_bin(contig_bin, log=_log)
    pileup_first = runinfo.check_pileup_head(pileup)
    # shared while this run reads the cache; exclusive (waiting for the runs that read it) only while it rebuilds it
    cache_lock = sitecache.CacheLock(cache, log=_log)
    _HELD_LOCKS.append(cache_lock)
    cache_lock.shared()
    asm_cached = _cached_assembly(cache, assembly)
    if asm_cached is not None:
        _prefetch_cache(cache)
    lengths = (dict(zip(asm_cached.names, asm_cached.lengths.tolist())) if asm_cached is not None
               else pio.fasta_lengths(assembly))
    cb = runinfo.match_contig_bin(cb_given, lengths, contig_bin, log=_log)
    if pileup_first not in lengths:
        _log(f"WARNING: the first contig of the pileup, {pileup_first!r}, is not in the assembly: was the pileup "
             f"made from reads mapped to this assembly?")
    bins = sorted(set(cb.values()))
    bin_idx = {b: i for i, b in enumerate(bins)}
    host_contigs = sorted(cb)
    host_set = set(host_contigs)
    # every contig is scored: binned ones leave-one-out (contamination), unbinned ones against all bins
    # (inclusion)
    targets = sorted(lengths)
    H = len(bins)
    _log(f"{len(lengths)} contigs, {H} bins, {len(host_contigs)} host contigs, {len(targets)} targets")
    if H == 1:
        _log("WARNING: the contig-bin table names one bin only: contamination detection is skipped (a contaminant is "
             "recognised by fitting its own bin worse than other bins or a genome without a bin, which needs at "
             "least two bins); binned contigs are kept untested, unbinned contigs are still tested for inclusion")

    # motif groups, from the records of a random sample of the sequence
    relevant = sorted(host_set | set(targets))
    sample_names = _sample_names(lengths, relevant, group_sample_bp, group_rng)
    calib_rng = _calibration_rng(calibration_seed, len(relevant), _grouping_draws(lengths, relevant, group_sample_bp))
    sample = _decoded(asm_cached, sample_names) if asm_cached is not None else pio.fasta_subset(assembly, sample_names)
    del asm_cached
    if strand_sites not in ("sum", "split", "auto", "groups"):
        raise ValueError(f"strand_sites must be 'sum', 'split', 'auto' or 'groups', not {strand_sites!r}")
    # a cache written with another numbering of the same groups is still valid: keep its labels.
    # Which group a position matched by several groups goes to: "sample" orders the groups by their record counts
    # in the sample (seed-dependent for motifs of similar frequency); "motif" by the motifs' expected frequency
    man_path = cache / "manifest.json"
    cached = sitecache.read_manifest(cache)
    group_of, motif_rank, group_rank = _motif_groups(sample, motifs, min_jaccard, complement_pairs, shared_sites,
                                                     (cached or {}).get("inputs", {}).get("group_of"))
    n_groups = max(group_of) + 1
    group_modtype = [next(motifs[i].mod_type for i in range(len(motifs)) if group_of[i] == g) for g in range(n_groups)]
    group_label = [",".join(motifs[i].key for i in range(len(motifs)) if group_of[i] == g) for g in range(n_groups)]
    _log(f"{len(motifs)} motifs -> {n_groups} groups (overlap from {sum(map(len, sample.values())) / 1e6:.0f} Mb)")

    # pass 1: pileup -> site cache (reused when inputs are unchanged)
    man = _site_cache_key(assembly, pileup, motifs, group_of, motif_rank, group_rank, len(relevant), complement_pairs,
                          strand_sites)
    paths = {"assembly": assembly, "pileup": pileup}
    reuse, why = sitecache.status(cache, man, paths)
    if not reuse:
        cache_lock.exclusive()  # waits for runs that read the old cache; then look again: one may have rebuilt it
        reuse, why = sitecache.status(cache, man, paths)
        if reuse:
            cache_lock.shared()
    if reuse:
        cached = sitecache.read_manifest(cache)
        parts = [str(cache / "sites" / Path(f).name) for f in cached["parts"]]  # wherever the cache now lives
        asm = EncodedAssembly(cache / "asm")
        _log(f"reusing site cache {cache} ({len(parts)} parts; {why})")
    else:
        _log(f"site cache {cache} is (re)built: {why}")
        # the old manifest goes first: a rebuild that is killed must not leave it describing parts and an
        # encoded assembly that have been partly rewritten (a later run with the old inputs would reuse them)
        man_path.unlink(missing_ok=True)
        asm = EncodedAssembly.write(pio.iter_fasta(assembly), cache / "asm")
        for f in (cache / "sites").glob("*.parquet") if (cache / "sites").exists() else []:
            f.unlink()
        wanted = None if len(relevant) == len(lengths) else {asm.index[c] for c in relevant}
        parts = extract_sites(asm, pileup, motifs, group_of, motif_rank, cache / "sites", wanted=wanted,
                              workers=workers, log=_log, group_rank=group_rank, pairing=complement_pairs,
                              strand_sites=strand_sites)
        sitecache.write_manifest(cache, man, parts, paths)
        cache_lock.shared()  # written: other runs may read it
    del sample
    cid = asm.index

    if not parts:
        raise runinfo.no_sites_error(pileup, pileup_first, lengths)
    # contig coverage (median reads per motif site, all sites): contigs below the call gate (min_contig_coverage)
    # get no call (status low_coverage); contigs below the estimate gate (est_cov) also don't feed the calibration
    # fragments and the estimates. Against Hi-C on ZymoFecal, flags on contigs below 5x were confirmed for 12.5%
    # (81% at >= 10x).
    # With --strand-sites auto or groups some occurrences are stored as two single-strand sites (column half); their reads
    # are doubled (contig_coverage), so that the coverage of a contig does not depend on how many of its sites were cut.
    cov_of = contig_coverage(parts)
    # motif groups whose methylation is partial on many contigs of many genomes are caller noise:
    # they are dropped from every pass below (caller fit, likelihood tables, evidence)
    drop = []
    if motif_noise_filter:
        rich = [cid[c] for c in host_contigs if cov_of.get(cid[c], 0.0) >= 10]
        cb_id = pl.DataFrame({"contig": [cid[c] for c in host_contigs], "bin": [bin_idx[cb[c]] for c in host_contigs]},
                             schema={"contig": pl.Int32, "bin": pl.Int32})
        noise = noisy_groups(parts, cb_id, rich, max_off_bin_share=noise_max_off_share)
        drop = noise.filter("noisy")["group"].to_list()
        _write(noise.join(describe_groups(motifs, group_of).select(pl.col("group").cast(pl.Int32), "mod_type", "motifs"), on="group", how="left"),
               out / "motif_noise.tsv")
        _log(f"motif noise filter: {len(drop)} of {noise.height} measured groups dropped (intermediate calls at their sites in "
             f">= 20% of bins): {', '.join(str(g) for g in drop)}")
    keep_groups = ~pl.col("group").is_in(drop)
    noise_dropped = list(drop)   # (the name drop is reused by the redundancy step below)
    counts = (pl.scan_parquet(parts).filter((pl.col("n") >= min_cov) & keep_groups)
              .group_by("group", "n", "k").agg(pl.len().alias("w")).collect())
    _log(f"{int(counts['w'].sum())} sites with coverage >= {min_cov}")
    _write(describe_groups(motifs, group_of, counts), out / "motif_groups.tsv")
    # caller model fitted with the bins as labels (a motif is methylated in some genomes, not in
    # others); the pooled fit collapses when few of many bins methylate a motif (dev log D19)
    host_bin = pl.DataFrame({"contig": [cid[c] for c in host_contigs], "bin": [bin_idx[cb[c]] for c in host_contigs]},
                            schema={"contig": pl.Int32, "bin": pl.Int32})
    counts_bin = (pl.scan_parquet(parts).filter((pl.col("n") >= min_cov) & keep_groups).join(host_bin.lazy(), on="contig")
                  .group_by("group", "bin", "n", "k").agg(pl.len().alias("w")).collect())
    # one methyltransferase seen through several motif variants is one piece of evidence (weights 1 / cluster size)
    group_w = np.ones(n_groups)
    if group_weights:
        group_w, wtab = redundancy_weights(counts_bin, motifs, group_of, n_groups)
        wtab = wtab.join(describe_groups(motifs, group_of).select(pl.col("group").cast(pl.Int32), "motifs"), on="group", how="left")
        _write(wtab, out / "group_weights.tsv")
        _log(f"redundant motif groups: {int((group_w < 1).sum())} groups in {wtab.filter(pl.col('cluster_size') > 1)['cluster'].n_unique()} "
             f"clusters down-weighted (effective groups {group_w.sum():.0f} of {n_groups})")
    det = fit_detection_by_bin(counts_bin, dict(enumerate(group_modtype)),
                               workers=workers or min(16, _cores()), log=_log,
                               group_names=dict(describe_groups(motifs, group_of).select("group", "motifs").iter_rows()))
    _write(detection_table(det), out / "detection_model.tsv")
    _log("detection model fitted")

    # units: host chunks (from contig lengths), targets, calibration fragments
    grid = Grid(grid_size, kernel=variation)
    n_ids = len(asm.names)
    chunk_offset = np.full(n_ids, -1, np.int64)
    n_chunks_of = {c: -(-lengths[c] // chunk_size) for c in host_contigs}
    off = 0
    for c in host_contigs:
        chunk_offset[cid[c]] = off; off += n_chunks_of[c]
    n_host_chunks = off
    # (windows of long unbinned contigs, the regional inclusion of --regional-inclusion, were removed in 0.12: no
    # benchmark gained an inclusion from them, and on ZymoFecal they placed long contigs the contig-level model gives
    # to an unknown genome; dev log D40)
    n_chunks_all = off
    unit_contigs = list(host_contigs)
    chunk_contig = np.repeat([cid[c] for c in unit_contigs], [n_chunks_of[c] for c in unit_contigs]).astype(np.int64)
    chunk_no = np.concatenate([np.arange(n_chunks_of[c]) for c in unit_contigs]) if unit_contigs else np.zeros(0, int)
    chunk_bin_all = np.concatenate([np.repeat([bin_idx[cb[c]] for c in host_contigs], [n_chunks_of[c] for c in host_contigs]),
                                    np.full(off - n_host_chunks, -1)]).astype(np.int64)
    target_of = np.full(n_ids, -1, np.int64)
    for i, c in enumerate(targets):
        target_of[cid[c]] = i
    frags = None
    if do_calibrate:
        hc_ok = [c for c in host_contigs if cov_of.get(cid[c], 0.0) >= est_cov]
        _log(f"calibration fragments from {len(hc_ok)} of {len(host_contigs)} host contigs with >= {est_cov:g}x")
        hc = pl.DataFrame({"contig": [cid[c] for c in hc_ok], "bin_idx": [bin_idx[cb[c]] for c in hc_ok],
                           "length": [lengths[c] for c in hc_ok]}, schema={"contig": pl.Int32, "bin_idx": pl.Int64, "length": pl.Int64})
        runinfo.check_calibration_contigs([lengths[c] for c in hc_ok], len(host_contigs), est_cov, frag_lengths)
        per_bin = fragments_per_bin(frag_budget, len(frag_lengths), H, frags_per_bin)
        frags = select_fragments(hc, frag_lengths, per_bin, calib_rng)
        _log(f"{frags.height} calibration fragments ({per_bin} per bin and length)")

    # pass 2: site cache -> likelihood tables
    tabs = unit_tables(parts, n_groups=n_groups, det=det, grid_size=grid_size, min_cov=min_cov, drop_groups=drop,
                       chunk_offset=chunk_offset, chunk_size=chunk_size, n_chunks=n_chunks_all, target_of=target_of,
                       n_targets=len(targets), frags=frags, workers=workers, log=_log,
                       targets_dir=None if tables_in_memory else tmp,
                       target_weight=(group_w.astype(np.float32) if group_weights and (group_w < 1).any()
                                      and not tables_in_memory else None))
    if isinstance(tabs["L_t"], RowFile):  # closed (removed) also if the run fails from here on
        _OPEN_TABLES.append(tabs["L_t"])
        tables_on_tmpfs()
    # (on disk the contig tables L_t got their weights row by row as the parts arrived, in unit_tables; with
    # --tables-in-memory they are weighted here, as before 0.12)
    if group_weights and (group_w < 1).any():
        wf = group_w.astype(np.float32)[None, :, None]
        for key in ("L_chunks", "L_frag") + (("L_t",) if tables_in_memory else ()):
            tabs[key] *= wf
        tabs["H_frag"] = (tabs["H_frag"][0] * wf, tabs["H_frag"][1] * wf)
    L_all = tabs.pop("L_chunks")
    keep = np.flatnonzero(tabs["chunk_sites"][:n_host_chunks] > 0)  # chunks without sites carry no information
    remap = np.full(n_chunks_all, -1, np.int64); remap[keep] = np.arange(len(keep))
    L_chunks = L_all[keep]
    del L_all
    chunk_bin, chunk_contig, chunk_no = chunk_bin_all[keep], chunk_contig[keep], chunk_no[keep]
    L_t, n_sites, n_sites_group = tabs["L_t"], tabs["n_sites_t"], tabs["n_sites_group_t"]
    _log(f"{len(keep)} host chunks of {chunk_size} bp; tables {L_chunks.nbytes / 1e9:.1f} GB (chunks), "
         f"{L_t.nbytes / 1e9:.1f} GB (contigs)")

    def chunk_index(contig_id, c):
        if chunk_offset[contig_id] < 0 or chunk_offset[contig_id] >= n_host_chunks or c >= n_chunks_of[asm.names[contig_id]]:
            return -1
        return int(remap[chunk_offset[contig_id] + c])

    # prior used by the calibration before p_unknown is estimated: 0.1, as in the calibration of 0.10
    p_cal = 0.1 if p_unknown is None else p_unknown
    params = {**provenance, "chunk_size": chunk_size, "grid_size": grid_size, "p_unknown": p_unknown, "min_cov": min_cov,
              "contam_eps": contam_eps}
    ffit = fit = None
    user_temperature = temperature
    model_kw = {"contam_eps": contam_eps}
    cal_taus = DEFAULT_TAUS if variation == "beta" else DEFAULT_SIGMAS
    if do_calibrate:
        _log("calibration with pseudo-contigs")
        chunks_of = fragment_chunks(frags, chunk_size, chunk_index)
        cal = calibrate(L_chunks, chunk_bin, H, group_modtype, grid, frags, tabs["L_frag"], chunks_of,
                        p_cal, H_frag=tabs["H_frag"], allow_sharpening=allow_sharpening,
                        leave_out=contig_chunks(frags["contig"].to_numpy(), chunk_contig),
                        taus=cal_taus, n_sites_frag=tabs["frag_sites"], community_only=relatives == "community-only",
                        log=_log, **model_kw)
        ffit, fit = cal["fragment_fit"], cal["fit"]
        names = dict(enumerate(bins))
        cal["lookalikes"] = cal["lookalikes"].select(
            pl.col("bin_idx").replace_strict(names, return_dtype=pl.Utf8).alias("bin"),
            pl.col("nearest_bin_idx").replace_strict(names, return_dtype=pl.Utf8).alias("nearest_bin"),
            "max_phi_difference", "has_lookalike")
        cal["fragments"] = cal["fragments"].with_columns(
            pl.col("bin_idx").replace_strict(names, return_dtype=pl.Utf8).alias("bin"),
            pl.col("contig").replace_strict(dict(enumerate(asm.names)), return_dtype=pl.Utf8)).drop("bin_idx")
        for name in ("summary", "tau_fit", "tau_groups", "temperature_fit", "temperature_by_length", "reliability", "lookalikes",
                     "assignability", "fragments"):
            _write(cal[name], out / "calibration" / f"{name}.tsv")
        tau = cal["tau"] if tau is None else tau
        params["relatives_statistic"] = rs = cal["relatives_test"]
        if rs is None:
            _log("relatives statistic: not computed (no unknown model with relatives to test: a single bin)")
        else:
            z = "n/a" if rs["statistic"] is None else f"{rs['statistic']:.2f}"
            _log(f"relatives statistic: {z} (log-loss gain of relatives over community only {rs['gain']:.4f} "
                 f"+- {rs['se']:.4f}{' over bins' if rs['se_over_bins'] else ''}; the 2-SE switch of 0.11 would choose "
                 f"{rs['switch_choice']}; " + ("used by --relatives switch)" if relatives == "switch" else
                                               "report only, the switch is removed)"))
        sw = cal["switch"]
        if relatives == "community-only" and sw["lam"] < 1:
            # the switch removed (WP3, U13 option E): calibrate() replaced the relatives the switch chose by the
            # community-only row the 2-SE rule falls back to, before its diagnostic tables were made; the relatives
            # test above stays in the log and in params.json as a report
            params["unknown_model_forced"] = {"switch_eta": sw["eta"], "switch_lam": sw["lam"],
                                              "switch_temperature": sw["temperature"],
                                              "community_temperature": cal["temperature"]}
        if relatives == "community-only" and fit["lam"] < 1:
            raise ValueError("--relatives community-only: the calibration returned an unknown model with relatives")
        if temperature is not None:  # a temperature given by the user overrides the fit, and any curve
            fit = dict(fit, temperature=float(temperature), curve=None)
        temperature = cal["temperature"] if temperature is None else temperature
        # the guard for calibrations without a usable temperature (calibrate.calibration_guard): on the default
        # path only (the deprecated switch reproduces 0.11.1), and not when the user fixed the temperature. With
        # --temperature-law sites the decisions use the law's temperature, not the grid's: that guard is checked on
        # the law after it is fitted (calibration_guard_law, below)
        params["calibration_guard"] = None
        threshold_given = contamination_threshold   # the false-flag report below stays at the threshold as given
        guarded = relatives != "switch" and user_temperature is None
        if guarded and temperature_law == "grid":
            guard = params["calibration_guard"] = calibration_guard(
                temperature, ffit.temps, int(ffit.kept.sum()), int((ffit.distinct & ffit.kept).sum()))
            if guard["fired"]:
                # fallback: no calls. Nothing reaches a threshold beyond 1, so no contig is flagged, included or
                # moved; the posteriors are still written (at the cap, for inspection only)
                contamination_threshold = include_threshold = include_threshold_unmethylated = float("inf")
                _log(f"WARNING: calibration guard: the calibrated temperature is at the grid cap ({guard['cap']:g}; "
                     f"{guard['pieces']} calibration pieces, {guard['test_b_pieces']} in test B): the calibration "
                     f"gives no usable temperature, so no contig is flagged, included or moved in this run "
                     f"(posteriors are written for inspection only); --temperature overrides this with an "
                     f"uncalibrated temperature")
        params["fitted_temperature"] = cal["fitted_temperature"]
        params["n_fragments"] = frags.height
        warm = {"init_w": cal["model"].w, "init_pi": cal["model"].raw_pi}
        unknown_params = (cal["eta"], cal["lam"])
        params.update(unknown_eta=cal["eta"], unknown_lam=cal["lam"])
        del cal
        _log(f"calibrated: tau={'per-group' if np.ndim(tau) else f'{tau:g}'}, temperature={temperature:g}")
    else:
        warm, unknown_params = {}, (None, 1.0)
        params["relatives_statistic"] = None
        _log("relatives statistic: not computed (no calibration)")
        params["calibration_guard"] = None
    tabs = None
    tau = (100.0 if variation == "beta" else 0.3) if tau is None else tau
    temperature = 1.0 if temperature is None else temperature

    if isinstance(L_t, RowFile):  # read next (scores): read back into the page cache during the final fit
        L_t.prefetch()
    model = FittedModel(L_chunks, chunk_bin, H, group_modtype, grid, tau, **warm, **model_kw)
    model.set_unknown_params(*unknown_params)
    # from here on the chunk tables are read only for the few mixed contigs of the regional step: kept in a temporary
    # file (memory-mapped, removed when the run ends) instead of memory, next to the model's own marginal copy
    spill_sync: list = []  # its write-back runs in the background (checked before the map is read)
    spilled = _spill(L_chunks, tmp, spill_sync, keep_pages=tables_in_memory)
    if spilled is not L_chunks:
        tables_on_tmpfs()
    L_chunks = spilled
    del spilled
    p_foreign = 1 - model.w
    _write(pl.DataFrame({"contig": [asm.names[i] for i in chunk_contig], "start": chunk_no * chunk_size,
                         "bin": [bins[b] for b in chunk_bin], "p_foreign": p_foreign}),
           out / "host_chunk_outliers.tsv")
    _log(f"robust host profiles: {int((p_foreign > 0.5).sum())} of {len(p_foreign)} chunks flagged as foreign to their bin")
    # a bin whose chunk weights still moved in the last round has no settled profile (two methylomes in
    # comparable shares under the alternating scheme): its chunk calls and its contigs' scores are not reliable
    unconverged = model.robust_unconverged()
    two_share, two_group = model.two_state_share()
    _log(f"two-state screen: {int((two_group >= 0).sum())} of {H} bins with a second methylation state in a motif group")
    if unconverged.any():
        _log(f"WARNING: robust host profile did not converge for {int(unconverged.sum())} of {H} bins "
             f"({', '.join(bins[b] for b in np.flatnonzero(unconverged)[:10])}{', ...' if unconverged.sum() > 10 else ''}): "
             f"the bin may hold two genomes in comparable shares (bin_evidence.tsv, column robust_fit)")

    params.update(tau=tau, temperature=temperature)

    # score every contig against every bin; binned contigs leave-one-out, so their own bin's profile
    # is built without them
    # (their Lp rows are the only ones the leave-one-out scores read: the rest is not kept. The unbinned prior reads
    # every contig's state terms, which the scoring computes row by row as it goes (state_terms): it used to
    # keep every contig's Lp row to the end of the run instead, 2 x the contig tables at the peak)
    unknown_prof = None   # the unknown hypothesis of the expected evidence: None = the community draw (log_pi)
    unknown_states = None  # the same as (l_off, l_on, c) for the reverse direction; None = the community draw's
    c_unb = None          # the unbinned-genome model's methylated share per group (--unknown-prior unbinned)
    sc = model.score(L_t, lp_rows=[i for i, c in enumerate(targets) if c in host_set],
                     state_terms=unknown_prior == "unbinned", spill_dir=None if tables_in_memory else tmp)
    _log(f"scores: {len(targets)} contigs against {H} bins and an unbinned genome")
    if unknown_prior == "unbinned":
        # the unbinned-genome model draws each motif group's state at the frequency seen among the unbinned
        # contigs that pass the estimate gate, not among the bins (model.unbinned_state_frequencies)
        ub = np.array([c not in host_set and cov_of.get(cid[c], 0.0) >= est_cov
                       and lengths[c] >= est_len for c in targets])
        off, on, q_bins = model.state_terms(sc)
        c_unb = unbinned_state_frequencies(off[ub], on[ub], q_bins, unknown_prior_strength)
        sc.Su_comm = np.logaddexp(np.log1p(-c_unb)[None] + off, np.log(c_unb)[None] + on).sum(1)
        sc.Su = unknown_score(sc.R, sc.Su_comm, model.eta, model.lam)
        # the same unknown as a profile, for the expected evidence (E is measured against the unknown the
        # posteriors use, not the community draw of the bins: contig-model review, 2026-11-27)
        unknown_prof = model.unbinned_profile(c_unb)
        unknown_states = (*model.state_split()[:2], c_unb)
        _write(pl.DataFrame({"group": np.arange(n_groups), "motifs": group_label, "methylated_among_bins": q_bins,
                             "methylated_among_unbinned": c_unb,
                             "unbinned_contigs_with_sites": (np.abs(on[ub] - off[ub]) > 1e-9).sum(0)}),
               out / "unbinned_prior.tsv")
        _log(f"unbinned-genome prior from {int(ub.sum())} unbinned contigs: methylated share per group "
             f"median {np.median(c_unb):.3f} (among bins {np.median(q_bins):.3f})")
        del off, on
        sc.off = sc.on = None
    elif unknown_prior != "bins":
        raise ValueError(f"unknown unknown_prior {unknown_prior!r}")
    # each contig's methylated fraction per group with its 95% interval (for the effect-size gate below). Group
    # weights were multiplied into the tables; gate_unweighted takes them out again, so that a group sharing its
    # weight with variants of the same methyltransferase keeps the interval its own sites give it
    gw = (group_w.astype(np.float64)[None, :, None] if gate_unweighted and group_weights and (group_w < 1).any() else None)
    phi_obs = _batched_summary(grid, lambda sl: L_t[sl].astype(np.float64) / (1.0 if gw is None else gw), len(targets))
    table_cells = L_t.shape[1] * L_t.shape[2]
    # the contigs' tables are not read after this point (the leave-one-out scores use the kept marginal rows):
    # freed before the evidence step, where the main process had its peak (6.3 GB on ZymoFecal)
    if isinstance(L_t, RowFile):
        L_t.close()  # the unlinked file is removed with its last descriptor
    del L_t
    diff = np.zeros(len(targets))
    llr_loo = np.zeros(len(chunk_bin))
    sole_contig = set()
    bin_chunks = np.bincount(chunk_bin, minlength=H)
    own_chunks: dict[int, list[int]] = {}
    for u, c in enumerate(chunk_contig):
        own_chunks.setdefault(int(c), []).append(u)

    # leave-one-out scores of the binned contigs, LOO_BATCH contigs at a time in whole-array steps (each contig
    # writes its own rows and chunks only: the batches run on threads)
    jobs = []
    for i, c in enumerate(targets):
        if c not in host_set:
            continue
        own = np.array(own_chunks.get(cid[c], []), dtype=np.int64)
        b = bin_idx[cb[c]]
        if len(own) and len(own) == bin_chunks[b]:
            sole_contig.add(c)  # leave-one-out would empty the bin: not an independent test
            continue
        jobs.append((i, b, own))

    def leave_out(batch):
        rows = np.array([i for i, _, _ in batch], np.int64)
        bs = np.array([b for _, b, _ in batch], np.int64)
        profs = model.loo_profiles(bs, [own for _, _, own in batch])
        model.loo_rescore_many(sc, rows, bs, profs)
        if gate_leave_out == "contig":
            # distance between the two 95% intervals: the contig's and that of its bin without the contig
            _, lo_b, hi_b, _ = grid.summarize(profs)
            gap = np.maximum(np.maximum(phi_obs[1][rows] - hi_b, lo_b - phi_obs[2][rows]), 0.0)
            diff[rows] = np.where(n_sites_group[rows] > 0, gap, 0.0).max(1)
        if regional_leave_out == "contig":
            for k, (_, _, own) in enumerate(batch):
                if len(own) >= 2:
                    llr_loo[own] = model.chunk_llr(own, profs[k:k + 1])
    batches = [jobs[s:s + LOO_BATCH] for s in range(0, len(jobs), LOO_BATCH)]
    binned = [i for i, c in enumerate(targets) if c in host_set]
    if table_cells < LOO_THREADS_MIN:  # small tables: Python-bound, threads only contend
        for batch in batches:
            leave_out(batch)
    else:
        with ThreadPoolExecutor(_n_threads()) as ex:
            list(ex.map(leave_out, batches))
    _log(f"leave-one-out scores: {len(binned) - len(sole_contig)} binned contigs ({len(sole_contig)} sole contigs of their bin)")

    # bin refinement: contamination of binned contigs, inclusion of unbinned ones
    given = np.array([bin_idx[cb[c]] if c in cb else -1 for c in targets])
    # expected methylation evidence (assignability) per contig, for its own bin (binned) or its best
    # bin (unbinned), and its coverage (median reads per motif site)
    best_bin = np.where(given >= 0, given, sc.S.argmax(1))

    def methylation_evidence(T_used, per_contig=False):
        # the expected log BF is linear in 1 / T: per_contig computes it at T = 1 and divides by each contig's T.
        # Against the unknown the posteriors use; for unbinned contigs also the reverse direction (the unknown over
        # the best bin, had the sites come from the unknown genome): E at the best bin alone describes that bin,
        # not the contig (contig-model review, 2026-11-27)
        ev, _, cov_, ev_rev = contig_evidence(parts, {cid[c]: i for i, c in enumerate(targets)}, best_bin, model, det,
                                              grid, 1.0 if per_contig else float(np.median(np.atleast_1d(T_used))),
                                              min_cov, group_weights=group_w if group_weights else None,
                                              drop_groups=drop, log=_log, unknown_prof=unknown_prof,
                                              reverse=given < 0, unknown_states=unknown_states)
        if per_contig:
            ev = ev / np.asarray(T_used, float)
            ev_rev = ev_rev / np.asarray(T_used, float)
        weak = ~(np.fmax(np.nan_to_num(ev, nan=0.0), np.nan_to_num(ev_rev, nan=0.0)) >= min_evidence)
        _log(f"methylation evidence: {int(weak.sum())} of {len(targets)} contigs below {min_evidence:g} (expected "
             f"log BF between the contig's bin (best bin if unbinned) and the {'unbinned' if unknown_prof is not None else 'community'}"
             f" genome model, both directions for unbinned contigs)")
        return ev, ev_rev
    # the core options that change the temperature fix it in the decision step below; the evidence follows it there
    core_late = do_calibrate and not core.decisions_default
    if not core_late:
        evidence, evidence_rev = methylation_evidence(temperature)
    # contamination calls only on contigs with enough coverage: against Hi-C on ZymoFecal, flags were
    # confirmed for 81% of contigs at >= 10x, 36% at 5-9x and 12.5% below 5x (most sites there have
    # 1-2 reads); inclusions were right at every coverage, so they are not restricted
    coverage = np.array([cov_of.get(cid[c], 0.0) for c in targets])
    L_arr = np.array([lengths[c] for c in targets], dtype=float)
    # two gates (0.13): the estimate gate (est_low, est_short) chooses the contigs the estimates learn from (unknown
    # share, contamination rate, regional weights), the call gate (low_cov, short) the contigs that may get a call. A
    # contig gets a call only when it passes both, so the call gate used is the stricter of the two
    est_low, est_short = coverage < est_cov, L_arr < est_len
    low_cov = coverage < max(min_contig_coverage, est_cov)
    # contigs shorter than min_contig_length get no decision either (status too_short): a 1 kb contig
    # holds a handful of motif sites, too few to tell genomes apart
    short = L_arr < max(min_contig_length, est_len)
    _log(f"length: {int(short.sum())} of {len(targets)} contigs shorter than {max(min_contig_length, est_len)} bp: no call "
         f"(too_short); {int(est_short.sum())} shorter than {est_len} bp left out of the estimates")
    testable = np.array([c in host_set and c not in sole_contig and n_sites[i] > 0 for i, c in enumerate(targets)])
    _log(f"coverage: {int((low_cov & (given >= 0)).sum())} of {int((given >= 0).sum())} binned and "
         f"{int((low_cov & (given < 0)).sum())} of {int((given < 0).sum())} unbinned contigs below "
         f"{max(min_contig_coverage, est_cov):g}x median site coverage: no call (low_coverage); "
         f"{int(est_low.sum())} below {est_cov:g}x left out of the estimates")
    # effect size a contamination call needs (D20): over motif groups, the largest distance between
    # the bin's methylated fraction and the contig's 95% credible interval for its own. Short
    # contigs with a real difference have wide intervals that still clear the bin's level; long
    # contigs with a small, precise shift do not.
    # gate_leave_out "none" (up to 0.10.x): the bin's level from the profile that still holds the contig, as a
    # point. "contig": the bin's 95% interval without the contig (computed in the loop above), as for the score:
    # a contig that is a large share of its bin otherwise pulls the bin's level toward itself and clears itself.
    phi_bin = grid.summarize(model.log_prof)[0]
    has = given >= 0
    if gate_leave_out != "contig":
        pb = phi_bin[given[has]]
        gap = np.maximum(np.maximum(phi_obs[1][has] - pb, pb - phi_obs[2][has]), 0.0)
        diff[has] = np.where(n_sites_group[has] > 0, gap, 0.0).max(1)
    bin_ev = bin_evidence_table(bins, grid.summarize(model.log_prof), n_sites_group, given)
    unmeth_bins = (bin_ev["status"] == "no_methylation_detected").to_numpy()
    if fit is None:  # no calibration: one temperature, the unknown model as set
        fit = {"temperature": float(temperature), "eta": model.eta, "lam": model.lam, "curve": None}
    # options of the decision rules that both calibration paths pass on
    rule_kw = dict(eps_gated=eps_gated, empty_bins=bin_chunks == 0 if siteless_bin_guard else None)

    # the one calibration function (calibrate.calibrate_decisions): at the default core options of 0.11 it is the
    # refine() call of 0.11 on the calibrated temperature and unknown model
    contigs = ContigScores(S=sc.S, Su_comm=sc.Su_comm, R={model.eta: sc.R} if model.eta else {}, given=given,
                           testable=testable, decidable=~est_low & ~est_short, n_sites=np.asarray(n_sites, float),
                           Su=sc.Su, Su_eta_lam=(model.eta, model.lam), can_call=~low_cov & ~short)
    rules = dict(contamination_threshold=contamination_threshold, include_threshold=include_threshold,
                 methylome_difference=diff, min_difference=min_methylome_difference, p_unknown=p_unknown,
                 unmethylated_bins=unmeth_bins, include_threshold_unmethylated=include_threshold_unmethylated,
                 **rule_kw)
    core_fit = dict(fit, user_temperature=user_temperature)
    if core.relatives == "switch" and ((core_fit["lam"] < 1 and model.eta and core_fit["eta"] != model.eta)
                                       or core_fit.get("curve") is not None):
        raise ValueError("the calibration core path expects the unknown model the contigs were scored with")
    res = calibrate_decisions(ffit, contigs, rules, core, fit=core_fit, log=_log)
    if do_calibrate and guarded and res.law is not None:
        # the guard on the temperature the decisions use (--temperature-law sites); fallback as above: the same
        # decisions again (the law is deterministic) with every threshold beyond 1
        guard = params["calibration_guard"] = calibration_guard_law(
            res.law, int(ffit.kept.sum()), int((ffit.distinct & ffit.kept).sum()))
        if guard["fired"]:
            _log(f"WARNING: calibration guard: the temperature law is at its cap ({guard['cap']:g} at 1000 sites; "
                 f"{guard['pieces']} calibration pieces, {guard['test_b_pieces']} in test B): the calibration "
                 f"gives no usable temperature, so no contig is flagged, included or moved in this run "
                 f"(posteriors are written for inspection only); --temperature overrides this with an "
                 f"uncalibrated temperature")
            inf = float("inf")
            res = calibrate_decisions(ffit, contigs, dict(rules, contamination_threshold=inf, include_threshold=inf,
                                                          include_threshold_unmethylated=inf),
                                      core, fit=core_fit, log=lambda *a, **k: None)
    ref = res.refinement
    if not core.decisions_default:
        temperature = res.T_contig
        fit = {k: v for k, v in res.fit.items() if k != "user_temperature"}
        params.update(temperature=float(np.median(np.atleast_1d(temperature))),
                      temperature_by_sites=res.law.table() if res.law is not None else None,
                      p_unknown_t1=res.p_unknown_t1, unknown_eta=fit["eta"], unknown_lam=fit["lam"])
    del contigs
    if core_late:
        # only the evidence: the coverage column stays the contig coverage computed above (all sites), as on the
        # 0.11 path (a3560c4 overwrote it with the evidence routine's own, NaN for a contig without motif sites)
        evidence, evidence_rev = methylation_evidence(temperature, per_contig=core.evidence_temperature == "contig")
    # long binned contigs: whole contig foreign, or partly the bin's and partly foreign along its length?
    # (chunk-level evidence from the robust host-profile fit; flags on mixed contigs are withdrawn and
    # their foreign segments reported)
    regional = None
    if regional_model and contam_eps > 0:  # at 0 the prior log-odds of a foreign chunk are infinite
        if regional_leave_out == "contig":
            # chunk evidence against the same profile as the contig's own score: the bin without the whole
            # contig. With only the chunk left out, the other chunks of a long foreign contig that makes up
            # much of a small bin vouch for it.
            llr_chunk = llr_loo / (float(np.median(np.atleast_1d(temperature))) if regional_tempered else 1.0)
        else:
            llr_chunk = (np.log(np.clip(p_foreign, 1e-12, 1 - 1e-12)) - np.log(np.clip(1 - p_foreign, 1e-12, None))
                         - np.log(contam_eps / (1 - contam_eps)))
        order = np.lexsort((chunk_no, chunk_contig))
        by_contig: dict[int, list[int]] = {}
        for k in order:
            by_contig.setdefault(int(chunk_contig[k]), []).append(int(k))
        tidx = {cid[c]: i for i, c in enumerate(targets)}
        long_u = [u for u in by_contig if len(by_contig[u]) >= 2 and u in tidx and given[tidx[u]] >= 0 and not est_low[tidx[u]]]
        post, chunk_post, w_flag = (regional_pattern([llr_chunk[by_contig[u]] for u in long_u]) if long_u
                                    else (np.zeros((0, 3)), [], np.array([1.0, 0.0, 0.0])))
        reg_p = np.full((len(targets), 3), np.nan)
        segments = [""] * len(targets)
        mixed = np.zeros(len(targets), bool)
        for j, u in enumerate(long_u):
            i = tidx[u]
            reg_p[i] = post[j]
            ks = by_contig[u]
            fk = [chunk_no[k] for k, pf in zip(ks, chunk_post[j]) if pf >= 0.5]
            segments[i] = ";".join(f"{c * chunk_size}-{min((c + 1) * chunk_size, lengths[targets[i]])}" for c in fk)
            # a flag is withdrawn when "mixed" explains the contig best; "vs_foreign" (up to 0.10.x) compared it
            # with "foreign" only, so a contig the chunks call a plain member was labelled mixed as well
            if ref.contaminant[i] and withdraw_as_mixed(post[j], regional_withdraw)[0]:
                mixed[i] = True
        ref.contaminant[mixed] = False
        ref.include_bin[mixed & (given >= 0)] = -1
        ref.candidate[mixed] = False
        # segment map: for contigs called mixed, which bin (or an unknown genome)
        # best explains each run of chunks along the contig, with its posterior. Reported only: nothing is
        # split, so a user can see whether a mixed contig joins two bins' sequences.
        seg_bins = [""] * len(targets)
        T0 = float(np.median(np.atleast_1d(temperature)))
        pu0 = min(max(ref.p_unknown, 1e-3), 1 - 1e-3)
        lbl = bins + ["unknown"]

        def segment_map(L_rows, nos, i, sc_=None):
            sc_ = model.score(L_rows) if sc_ is None else sc_
            lg = np.concatenate([sc_.S / T0 + np.log1p(-pu0) - log_bins(H, T0), (sc_.Su / T0 + np.log(pu0))[:, None]], 1)
            pr = np.exp(lg - lg.max(1, keepdims=True)); pr /= pr.sum(1, keepdims=True)
            best, pbest = pr.argmax(1), pr.max(1)
            runs, start = [], 0
            for k in range(1, len(best) + 1):
                if k == len(best) or best[k] != best[start]:
                    lo, hi = int(nos[start]) * chunk_size, min((int(nos[k - 1]) + 1) * chunk_size, lengths[targets[i]])
                    runs.append(f"{lo}-{hi}:{lbl[best[start]]}({pbest[start:k].mean():.2f})")
                    start = k
            return ";".join(runs)
        # the chunks of all mixed contigs scored in one call (one call per contig cost about a second each on
        # ZymoFecal, mostly the profiles' exponentials and per-group products, for a few chunks)
        mixed_u = [u for u in long_u if mixed[tidx[u]]]
        if mixed_u:
            all_ks = np.concatenate([np.asarray(by_contig[u], np.int64) for u in mixed_u])
            for w in spill_sync:
                w.check()
            sc_all = model.score(L_chunks[all_ks])
            at = 0
            for u in mixed_u:
                ks = by_contig[u]
                rows = slice(at, at + len(ks))
                at += len(ks)
                seg_bins[tidx[u]] = segment_map(None, chunk_no[ks], tidx[u],
                                                SimpleNamespace(S=sc_all.S[rows], Su=sc_all.Su[rows]))
        regional = {"p": reg_p, "segments": segments, "mixed": mixed, "segment_bins": seg_bins}
        _log(f"regional: {len(long_u)} binned contigs with >= 2 chunks; {int(mixed.sum())} flags withdrawn as mixed "
             f"(partly the bin's, partly foreign along the contig)")
    # the share of a bin's judged sequence its flagged contigs hold (bin_evidence.tsv; reporting only: the option
    # --max-flagged-share, which withheld every flag of a bin above a share, was removed in 0.12)
    judged = testable & ~low_cov & ~short
    flagged_share = flagged_share_per_bin(given, ref.contaminant, judged, L_arr, H)
    merged_bins = np.zeros(H, bool)   # (the warning merged_bin_suspected_flags_not_applied is never raised since 0.12)
    bin_ev = bin_ev.with_columns(
        pl.Series("robust_fit", np.where(unconverged, "not_converged", "converged")),
        pl.Series("flagged_share", flagged_share),
        pl.Series("two_state_share", two_share),
        pl.Series("two_state_group", [group_label[g] if g >= 0 else "" for g in two_group]),
        pl.Series("warning", [";".join(w for w, on in (("merged_bin_suspected_flags_not_applied", merged_bins[b]),
                                                       ("two_methylation_states", two_share[b] >= two_state_warning),
                                                       ("large_flagged_share", flagged_share[b] >= two_state_warning and not merged_bins[b]),
                                                       ("profile_not_converged", unconverged[b])) if on)
                              for b in range(H)]))
    if (two_share >= two_state_warning).any():
        tb = np.flatnonzero(two_share >= two_state_warning)
        _log(f"WARNING: {len(tb)} bins show two methylation states in a motif group among their chunks (the smaller state "
             f"holds >= {two_state_warning:g} of the evidence; bin_evidence.tsv, two_state_share): two genomes or strains in the bin, or part of one genome in another state. "
             + ", ".join(f"{bins[b]} ({two_share[b]:.2f})" for b in tb[:10]))
    # don't include contigs whose sequence the target bin already holds (strain variants, haplotigs):
    # methylation can't see redundancy (D21)
    redundancy = np.full(len(targets), np.nan)
    redundant_with = np.full(len(targets), "", dtype=object)
    if max_redundancy < 1:
        inc = np.flatnonzero(ref.include_bin >= 0)
        members: dict[int, list[int]] = {}
        for i, c in enumerate(targets):
            if given[i] >= 0 and not ref.contaminant[i]:
                members.setdefault(int(given[i]), []).append(cid[c])
        # redundancy_order (user ruling 2026-12-02): "coverage" (default) takes a bin's candidates closest to the
        # bin's coverage first (|log(coverage / bin coverage)|, the coverage_fold of the placement warnings; ties by
        # probability, length, name), "probability" the most probable first; each accepted one joins the bin
        # before the next is compared, so overlapping unbinned copies of one region (strain copies) are not all
        # included. "independent" (up to 0.13.0) compares every candidate with the given bin only.
        order = normalise_order(redundancy_order)
        with np.errstate(invalid="ignore", divide="ignore"):
            fold = coverage[inc] / pwarn.bin_mean_coverage(coverage, L_arr, given, H)[ref.include_bin[inc]]
        rank = candidate_ranks(order, [cid[targets[i]] for i in inc], ref.p_best_alt[inc], coverage_fold=fold,
                               length=L_arr[inc], names=[targets[i] for i in inc])
        red_inc, over = inclusion_redundancy_detail(asm, [(cid[targets[i]], int(ref.include_bin[i])) for i in inc],
                                                    members, rank=rank, max_redundancy=max_redundancy)
        redundancy[inc] = red_inc
        for i, ov in zip(inc, over):
            redundant_with[i] = ";".join(f"{asm.names[c]}:{s:.2f}" for c, s in ov)
        drop = inc[redundancy[inc] >= max_redundancy]
        ref.include_bin[drop] = -1
        _log(f"redundancy ({order} order): {len(drop)} of {len(inc)} inclusions dropped (>= {max_redundancy:g} of "
             f"their k-mers already in the bin)")
    # placement warnings (on by default; they block nothing): how far each placed contig is from the bin it is
    # placed into in coverage, GC and tetranucleotide composition (user, 2026-11-27: "Add a warnings cokumns and put
    # all warnings there. Also use the kmer as a warning. Report the magnitude of the divergence")
    warn = None
    if placement_warnings:
        t_w = time.time()
        pi = np.flatnonzero(ref.include_bin >= 0)
        warn = {"coverage_fold": np.full(len(targets), np.nan), "gc_z": np.full(len(targets), np.nan),
                "kmer_distance_ratio": np.full(len(targets), np.nan),
                "warnings": np.full(len(targets), "", dtype=object), "placed": np.zeros(len(targets), bool)}
        warn["placed"][pi] = True
        # coverage: the bin as given (before refinement), length-weighted over its contigs with coverage
        bcov = pwarn.bin_mean_coverage(coverage, L_arr, given, H)
        with np.errstate(invalid="ignore", divide="ignore"):
            warn["coverage_fold"][pi] = coverage[pi] / bcov[ref.include_bin[pi]]
        # composition: the bin's contigs that are not flagged, as the redundancy check uses them
        wmembers: dict[int, list[int]] = {}
        for i, c in enumerate(targets):
            if given[i] >= 0 and not ref.contaminant[i]:
                wmembers.setdefault(int(given[i]), []).append(cid[c])
        res = composition.composition_measures(asm, [(cid[targets[i]], int(ref.include_bin[i])) for i in pi],
                                               wmembers, asm.names, bins, seed=seed, max_window=int(warn_max_window),
                                               threads=workers or min(16, _cores()))
        for i, r in zip(pi, res):
            warn["gc_z"][i] = r["gc_z"]
            warn["kmer_distance_ratio"][i] = r["ratio"]
            warn["warnings"][i] = pwarn.format_warnings(pwarn.warning_items(
                warn["coverage_fold"][i], r["gc_z"], r["ratio"], warn_coverage_fold, warn_gc_z, warn_kmer_ratio))
        kinds = {k: int(sum(any(x.startswith(k + "=") for x in w.split(";")) for w in warn["warnings"][pi]))
                 for k in pwarn.ORDER}
        n_any = int((warn["warnings"][pi] != "").sum())
        n_na = {"coverage": int(np.isnan(warn["coverage_fold"][pi]).sum()),
                "gc": int(np.isnan(warn["gc_z"][pi]).sum()), "kmer": int(np.isnan(warn["kmer_distance_ratio"][pi]).sum())}
        params.update(placement_warnings_result=dict(placements=len(pi), warned=kinds, any=n_any,
                                                     not_assessable=n_na))
        _log(f"placement warnings: {n_any} of {len(pi)} placements warned (coverage {kinds['coverage']}, gc "
             f"{kinds['gc']}, kmer {kinds['kmer']}; not assessable: coverage {n_na['coverage']}, gc {n_na['gc']}, "
             f"kmer {n_na['kmer']}); cut-offs coverage {warn_coverage_fold:g}x either way, |gc z| > {warn_gc_z:g}, "
             f"kmer ratio >= {warn_kmer_ratio:g}; nothing blocked; {time.time() - t_w:.1f} s")
        # context of flags and placements (contig-model review 2026-11-27, item 8; reported only): coverage ratio, GC
        # difference and the reference bin's methylated motifs on the contig, against the contig's own bin for a flag
        # or move and the bin it is placed into for an inclusion
        t_c = time.time()
        flagged = ref.contaminant & (given >= 0)
        inc = (ref.include_bin >= 0) & (given < 0)
        ctx_rows = np.flatnonzero(flagged | inc)
        ref_bin = np.where(flagged, given, np.where(inc, ref.include_bin, -1))
        need = np.zeros(len(targets), bool)
        need[ctx_rows] = True
        need |= np.isin(given, np.unique(ref_bin[ctx_rows]))
        gc = np.full(len(targets), np.nan)
        for i in np.flatnonzero(need):
            cnt = np.bincount(np.asarray(asm.seq(cid[targets[i]])), minlength=5)
            acgt = int(cnt[:4].sum())
            gc[i] = float(cnt[1] + cnt[2]) / acgt if acgt else np.nan
        bin_meth = phi_bin >= 0.5
        if noise_dropped:
            bin_meth[:, np.asarray(noise_dropped, np.int64)] = False
        ctx = pwarn.flag_context(ctx_rows, ref_bin, coverage, L_arr, gc, given, H, bin_meth, n_sites_group,
                                 phi_obs[0])
        ctx["context_bin"] = np.array([bins[b] if b >= 0 else "" for b in ref_bin], dtype=object)
        ctx["context_rows"] = np.zeros(len(targets), bool)
        ctx["context_rows"][ctx_rows] = True
        warn["context"] = ctx
        _log(f"flag context: {len(ctx_rows)} flagged or included contigs (coverage ratio, GC difference, host motifs); "
             f"of {int(flagged.sum())} flags, {int(((ctx['host_motifs_unmethylated'] > 0) & (ctx['host_motifs_methylated'] == 0) & flagged).sum())} "
             f"read every host motif with sites unmethylated, {int(((ctx['host_motifs_no_sites'] > 0) & (ctx['host_motifs_unmethylated'] == 0) & (ctx['host_motifs_methylated'] == 0) & flagged).sum())} "
             f"have no site of a host motif; {time.time() - t_c:.1f} s")
    p_unknown = ref.p_unknown
    params.update(p_unknown=p_unknown, contamination_rate=ref.eps,
                  contamination_detection="skipped: one bin only" if H == 1 else "done")
    P = posterior(sc.S, sc.Su, p_unknown, temperature)
    if ffit is not None:
        # how the deployed posteriors behave on the calibration fragments (true members scored without their
        # contig): false-flag rate per length, and reliability at the priors and temperature actually used
        dfit = dict(fit, eta=fit["eta"] if fit["eta"] else 0.05)
        if not isinstance(fit.get("curve"), SitesLaw):
            dfit = dict(dfit, temperature=float(np.median(np.atleast_1d(temperature))), curve=None)
        _write(pl.DataFrame(ffit.false_flags(dfit, p_unknown, ref.eps, threshold_given, min_methylome_difference)),
               out / "calibration" / "false_flag_rate.tsv")
        _write(pl.DataFrame(ffit.deployed_reliability(dfit, p_unknown, ref.eps)), out / "calibration" / "reliability_deployed.tsv")
        # calibration where calls are made (P 0.9-0.999), against the unknown the decisions use (report only)
        ff_dep = ffit.with_unknown_shares(c_unb) if c_unb is not None and ffit.state_off is not None else ffit
        chk = calibration_check(ff_dep, temperature, dfit["eta"], dfit["lam"], p_unknown, bins)
        _write(pl.DataFrame(chk), out / "calibration" / "calibration_check.tsv")
        for r in chk:
            if r["length"] == "all":
                oe = "n/a" if not np.isfinite(r["observed_over_expected"]) else (
                    f"{r['observed_over_expected']:.2f} [{r['lo95']:.2f}, {r['hi95']:.2f}]")
                _log(f"calibration check, test {r['test']}: {r['pieces']} pieces at P {r['p_lo']:g}-{r['p_hi']:g}, "
                     f"{r['observed_errors']} errors against {r['expected_errors']:.1f} expected (observed / expected "
                     f"{oe}){'; most from ' + r['top_source_bins'] if r['top_source_bins'] else ''}")
    write_outputs(out, targets, lengths, given, bins, ref, n_sites, sole_contig, P, diff, redundancy, redundant_with=redundant_with,
                  evidence=evidence, evidence_reverse=evidence_rev, min_evidence=min_evidence, coverage=coverage, low_coverage=low_cov, too_short=short,
                  regional=regional, warnings=warn,
                  withhold_candidates=bool((params.get("calibration_guard") or {}).get("fired")))
    _write(bin_ev, out / "bin_evidence.tsv")
    for w in spill_sync:  # never read (no mixed contig): the outputs stand, but the folder had a write error
        if w.failed() is not None:
            _log(f"WARNING: the chunk tables' temporary file in {out} could not be written to disk ({w.error}); "
                 f"it was not needed for the results")
    _log(f"refinement: p_unknown={p_unknown:.3f}, contamination rate={ref.eps:.3f}; "
         f"{int(ref.contaminant.sum())} of {int(testable.sum())} testable binned contigs flagged, "
         f"{int(((ref.include_bin >= 0) & (given < 0)).sum())} of {int((given < 0).sum())} unbinned included, "
         f"{int(((ref.include_bin >= 0) & (given >= 0)).sum())} contaminants moved to another bin")
    if write_motif_fit:
        # per contig and motif group: the contig's methylated fraction next to its bin's (binned
        # contigs) or its best alternative bin's (unbinned contigs)
        ref_bin = np.where(given >= 0, given, np.where(ref.best_alt < H, ref.best_alt, -1))
        ui, gi = np.nonzero(n_sites_group)
        rb = ref_bin[ui]
        _write(pl.DataFrame({
            "contig": pl.Series(targets)[ui], "group": gi, "motifs": pl.Series(group_label)[gi],
            "n_sites": n_sites_group[ui, gi], "phi_observed": phi_obs[0][ui, gi],
            "phi_observed_lo95": phi_obs[1][ui, gi], "phi_observed_hi95": phi_obs[2][ui, gi],
            "reference_bin": [bins[b] if b >= 0 else "" for b in rb],
            "phi_bin": np.where(rb >= 0, phi_bin[np.maximum(rb, 0), gi], np.nan)}), out / "motif_fit.tsv")

    mean, lo, hi, pp = grid.summarize(np.concatenate([model.log_prof, model.log_pi[None]], 0))
    nb = H + 1
    _write(pl.DataFrame({
        "bin": np.repeat(bins + ["_population_prior_"], n_groups), "group": np.tile(np.arange(n_groups), nb),
        "motifs": np.tile(group_label, nb), "phi_mean": mean.ravel(), "phi_lo95": lo.ravel(), "phi_hi95": hi.ravel(),
        "p_phi_gt_0.5": pp.ravel()}), out / "host_profiles.tsv")
    runinfo.write_params(out / "params.json", runinfo.finish(params))
    from . import _rs
    _log("kernels ran: " + (", ".join(f"{k} {v['compiled']} compiled / {v['numpy']} numpy" for k, v in _rs.ran().items())
                            or "no kernel calls"))
    _log(f"done -> {out}; peak memory {runinfo.peak_rss_gb():.2f} GB (main process), "
         f"{runinfo.peak_rss_gb(children=True):.2f} GB (largest worker process)")
    return out
