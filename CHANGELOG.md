# Changelog

Versions follow semantic versioning (see `CLAUDE.md`). Each entry lists what changed and its measured
effect on the benchmark suite (`benchmarks/benchmark_suite.py`; history in the dev log).

## 0.14.0 (2026-12-02): redundancy check sequential, candidates closest to the bin's coverage first

**Results change: overlapping inclusions into one bin.** The redundancy check compared each inclusion candidate
only with the bin as given, so several unbinned contigs that overlap each other (strain copies of one region) could
all be included into the same bin. Now the candidates of a bin are checked one after another and each accepted one
joins the bin's k-mers before the next is compared (`--redundancy-order coverage`, the new default; user ruling
2026-12-02). Order: closest to the bin's coverage first (smallest |log(contig coverage / bin coverage)|, the
`coverage_fold` of the placement warnings), then higher probability, longer, contig name.
`--redundancy-order probability` takes the most probable first (`sequential`, its name up to 0.13.0, still works);
`--redundancy-order independent` gives the behaviour of 0.13.0 back.

- New column `redundant_with` in `contig_decisions.tsv`: for a contig dropped by the redundancy check, the contigs
  (given members, or candidates accepted before it) holding its 21-mers, as `name:share`.

Measured (one run each). Development, the 30 realistic communities of set 2 (calibration seed 1, rerun) and the grid,
strain pairs, twins and strain mix (redundancy step replayed on the stored 0.13.0 runs; the replay reproduces the
rerun exactly on the 30 communities), scorer of the 0.13.0 scores, contigs of at least 10x and 5 kb: E1 and E2
unchanged everywhere; E3 inclusion recall realistic 1,710/1,876 -> 1,707/1,876, pairs 1,298 -> 1,297/1,500, twins
360 -> 358/370, strain mix 601 -> 599/608, grid unchanged; E4 inclusion precision realistic 2,722/2,758 ->
2,715/2,751, others unchanged in rate. The 18 right placements dropped share sequence (repeats, duplicated contigs)
with another contig of their own genome accepted first; the development sets hold no strain copies to remove.
Real samples (exploratory, replay on the stored 0.13.0 decisions): six Hi-C samples 28 placements dropped (Hi-C
agreed with 13, disagreed with none); anaerobic digester inclusions 607 -> 269, into single-contig bins 468 -> 171,
CheckM2 summed contamination 1,603.5 -> 1,261.0 (original bins 1,046.5).

Known limitations: of overlapping candidates only the one closest to the bin's coverage is kept, which is not
always the right strain; a right contig that shares repeats with an accepted contig of its own genome can be
dropped (18 on the development sets); inclusions that do not overlap each other are not limited, so a weakly
separated sample can still receive many (anaerobic digester: 171 into single-contig bins).

## 0.13.0 (2026-11-28): Breaking: calls only from 10x and 5 kb; genomes without a bin modelled from the unbinned contigs; no half-sites

**Breaking (behaviour): the call gate.** By default EpiRefine makes calls only for contigs of at least 10x and 5 kb
(was 5x and 1 kb). The estimates keep learning from contigs of at least 5x and 1 kb (the new estimate gate,
`--estimate-min-coverage`, `--estimate-min-length`). `--min-contig-coverage 5 --min-contig-length 1000` gives the
old gate back.

**Results change** with the new model of a genome without a bin (`--unknown-prior unbinned`) and with the sites
of the two strands kept apart where they belong to different motif groups (`--strand-sites groups`). Measured
(development data: the 30 realistic communities built from the development isolates, calibration seed 1, scorer
of the evaluation rules D125-D127, contigs of at least 10x and 5 kb; one run each):

| | 0.12.0 | 0.13.0 |
|---|---|---|
| E1 flag precision | 413/420 (98.3%) | 413/420 (98.3%) |
| E2 flag recall | 413/418 (98.8%) | 413/417 (99.0%) |
| E3 put-back recall | 725/785 (92.4%) | 675/789 (85.6%) |
| E4 placement precision | 1,009/1,443 (69.9%) | 939/954 (98.4%) |

Wrong placements fall from 434 to 15; 50 fewer missing contigs are put back. The E2 and E3 denominators move because
`no_methylation_evidence` contigs are left out of them (below). ZymoFecal (development, Nanomotif 1.3.0 motifs,
calibration seed 1, one full-size run of the decisions this version keeps, at commit 778cd34): flags at 10x and above
88 -> 94, inclusions 367 -> 347 (0.12.0 also made calls on contigs of 1-5 kb), Hi-C at 10x and above flags 7 right /
1 wrong / 1 missed in both, inclusions agreeing 26 of 28 -> 24 of 26 judged; main-process peak memory 17.9 -> 21.1
GiB (the scoring step reads every contig's row for the unbinned-genome model).

Monoculture training suite (`benchmarks/results.tsv`, mono_train_1..6 with their standard motif tables, snapshot of
c4bed0b, private site caches; development): contaminants found 94.81% -> 98.40%, flag precision 100% in both,
contigs put back 89.55% -> 87.18%, wrongly placed 2.0 -> 0.83 per scenario, completeness after 98.33% -> 94.26%,
contamination after 0.42% -> 1.84% (0.12.0rc1 row, same code as 0.12.0). The suite's recall and precision leave out
contigs without a call, and there are more of them now (its pileups are thinned to 3-60x); its bin quality counts
every contig, and a contig without a call stays where the binner put it.

**The evidence fix changes statuses, not calls.** On the 30 communities 704 statuses change (582 contigs
`no_methylation_evidence` -> `unbinned`, 122 `kept` -> `no_methylation_evidence`); the flag, inclusion and
refined-bin files are byte-identical in 30 of 30. It adds about 200 s to the evidence step on a sample of ZymoFecal's
size (105 -> 308 s, one full-size run each; that step runs on one thread).

**Reports and warnings add outputs and change no call** (placement warnings, context of flags and inclusions,
calibration check, checks of the caller fit).

**Open point.** The default cut-offs of the placement warnings (coverage 3-fold, GC |z| > 4, k-mer ratio 1.5) were
chosen with six real community samples with Hi-C in view. The user has not yet ruled on them.

### Known limitations
- Wrong placements that remain go into bins with no methylation of their own (empty or missing motif tables), from
  contigs with no methylated motif group in the table: 15 on the 30 realistic communities, in 3 source-genome / bin
  pairs. The development benchmark holds too few such pairs to show a fix.
- The temperature is fitted with the calibration's own model of a genome without a bin (the community draw, at an
  unknown share of 0.1), not with the model and share the decisions use; `calibration_check.tsv` reports the
  calibration at the decisions' settings (see `docs/outputs.md`).
- The evidence step is about 200 s slower on a sample of ZymoFecal's size (above).
- Site caches written by 0.12.0 or earlier hold `--strand-sites sum` sites and are rebuilt at the default (see
  Changed).

### Added
- **Calibration where calls are made, per run** (contig-model review 2026-11-27, item 4). New
  `calibration/calibration_check.tsv` and one log line per test: the calibration pieces whose top probability lies in
  [0.9, 0.999), at the temperature, unknown share and unknown-genome model of the decisions, by test (A: bin present;
  B: bin removed, the pieces of the temperature fit; B_all: bin removed, every piece, look-alike bins included) and
  piece length: observed and expected errors, their ratio with a 95% interval over resamples of whole bins, and the
  three bins with most errors. The pieces now carry their state terms so that their unknown can be the deployed one.
  Report only.
- **Context of flags and inclusions** (contig-model review 2026-11-27, item 8). With the placement warnings,
  `contig_decisions.tsv` gains `context_bin`, `coverage_ratio`, `gc_difference`, `host_motifs_methylated`,
  `host_motifs_unmethylated` and `host_motifs_no_sites`, for flagged and moved contigs against their own bin and
  for inclusions against the bin they go into, the contig left out of the bin's numbers. Reported only;
  `--no-warnings` leaves them out.
- **`--strand-sites groups`** (now the default; see "Changed"). The two strands of an occurrence are summed only when
  their bases are sites of the same motif groups; otherwise each strand is its own site. It removes the half-sites
  that `sum` makes when one strand's base is also another motif's site (they read about 0.5 in a genome that
  methylates only one of the motifs). Ordinary palindromes and complement pairs stay summed. Measured on 40
  development isolates: methylated 6mA two-strand sites with one own strand 14,763 -> 0, mid-range share of N-motifs
  (GANTC out) 26.8 -> 1.4 points above the other motifs; simple-scorer errors 91 -> 93 of 2,385 pieces.
- **Checks of the caller fit** (site model review, 2026-11-27). The fit of the caller model now warns in the log,
  one line per kind naming the motif groups: an optimiser that did not report convergence (its result is used as
  before: the best of its starting points), a methylated component with a mean below 0.6, a concentration at its
  bound, and a methylated component that rests on a single labelled bin. `detection_model.tsv` gains `omega` (the
  fitted share of methylated sites in the bins labelled methylated, empty when the component is the modification
  type's) and `meth_bins` (the number of bins labelled methylated). Nothing else changes: on the example data and
  the 30 realistic development communities every other output file is byte-identical to the code before, and the
  old columns of `detection_model.tsv` are identical. How often the warnings fire there (development): no
  convergence 4 fits in 4 of 30 communities; methylated mean below 0.6 15 groups in 13; concentration at a bound 0;
  one labelled methylated bin 1,195 groups in 30 (a motif methylated by one genome is the usual case in those
  communities).
- **Placement warnings in `contig_decisions.tsv`** (user, 2026-11-27: "Add a warnings cokumns and put all warnings
  there. Also use the kmer as a warning. Report the magnitude of the divergence"). For every placement (inclusion or
  move), measured against the bin the contig is placed into: `coverage_fold` (the contig's coverage over the bin's
  length-weighted mean coverage, from its contigs as given), `gc_z` (the contig's GC against 200 windows of its
  length from the bin) and `kmer_distance_ratio` (tetranucleotide distance over the 99th percentile of the same
  windows' distances; contigs of 100 kb and more through their 50 kb windows; empty when the bin cannot hold 20
  disjoint windows). Column `warnings`: `coverage` at 3x either way, `gc` at |z| > 4, `kmer` at ratio 1.5, written
  as `coverage=3.4x_above_bin;gc=+5.2sd;kmer=1.8x_bin_range` (cut-offs: `--warn-coverage-fold`, `--warn-gc-z`,
  `--warn-kmer-ratio`; window cap `--warn-max-window`). On by default; they block nothing and change no decision.
  `--no-warnings` leaves the four columns out, and the output is then byte-identical to a run without this change.
  A k-mer check that blocked placements (`--kmer-check`, never released) became the `kmer` warning; its options, the
  status `kmer_mismatch` and the label `dropped_kmer_mismatch` are gone. Measured (development, 30 realistic
  communities): decisions identical with the warnings on and off in 30 of 30, and identical to the code before; 35
  of 913 right placements (3.8%; 30 of them plasmid or virus pieces, mostly by coverage, since every genome there is
  thinned to one coverage) and 8 of 13 wrong ones warned; cost 21 s in all (2%), memory unchanged. Six real
  community samples with Hi-C (previously run; exploratory): 56 of 407 placements warned (13.8%; coverage 6.4%, GC
  7.1%, k-mer 2.9%); Hi-C agreed with 30 of the 32 warned placements it could judge and with all 242 unwarned ones;
  the two it disagreed with carry the GC and k-mer warnings.

### Performance
- **Scoring in batches under the unbinned prior** (memory regression of 0.13.0, design note
  `memory_regression_0.13.0_2026-11-28.md`, option 1). `--unknown-prior unbinned` switched batched scoring off: the
  whole contig table was read and a second full copy (every contig's marginal rows, `Lp`) was built and kept to the
  end of the run, though only the unbinned prior (one row at a time) and the leave-one-out scores (binned contigs)
  read it. Now the unbinned prior's per-row terms are computed in each batch and only the binned contigs' rows are
  kept. The arithmetic of every row is unchanged: the community terms of a large table are BLAS products over all
  contigs at once, whose last bits depend on how BLAS splits the rows over its threads, so the batches write their
  marginal rows to a temporary file in the temp folder (group by group) and those products still run over all
  contigs; the temp folder needs about one more contig-table size during the scores step (if it cannot be written
  the old path runs). Tables of at most 8,192 contigs are scored at once as before. Output files byte-identical:
  tests for batch sizes 2,048/4,096 (model) and 16/32/48 (pipeline, one and three workers) against the old path.
- **Contig coverage taken part by part** (same design note, option 2). The median reads per motif site of every
  contig ran as one query over all site-cache parts, which under `--strand-sites groups` also read the half column
  (about 26 bytes per site: the coverage ridge of every large sample). Now each part is read alone and the sites of
  a contig split across parts are collected and its median taken at the end (`contig_coverage`): the same median,
  the half rule `n * (1 + half)` included. Output files byte-identical; test with contigs split across parts.
- **Reverse evidence on threads** (same design note, option 3). The reverse direction of the expected evidence
  (the unknown over the best bin, for every unbinned contig) took its log-sums along the grid on one thread. They now
  run on the evidence step's threads, row by row; the batches and the marginal products are unchanged, so the values
  are the same bits for any thread count (test against the one-thread loop). It is still computed for every
  unbinned contig: restricting it to contigs above the estimate gate would be faster but would write NaN evidence
  for the others (an option for the user, not taken).
- **Measured, the three changes above together** (ZymoFecal, development, Nanomotif 1.3.0 motifs, seed 1,
  calibration seed 1, 12 workers, warm site cache; one run of 4b119e0 against the stored run of 851b3c7; shared,
  loaded machine (1-minute load 2.9 at the start against 1.2), so the times are not speed evidence): all 14 output files and the calibration folder
  byte-identical (`params.json` differs only in run-specific entries). Main-process peak 21.09 -> 18.41 GiB, now set
  by the calibration stage (17.9 / 18.2 GiB sampled in both runs, unchanged code). By stage, main-process peak
  (sampled): coverage median 19.97 -> 6.34 GiB, scores 20.67 -> 14.23, evidence 20.93 -> 16.79. Summed anonymous
  memory peak 26.12 -> 26.01 GiB (the unit tables, unchanged); cgroup peak 33.7 -> 29.4 GiB. Time: evidence step
  339 -> 225 s; scores + unbinned prior + leave-one-out 174 -> 215 s (the temporary file); calibration, which did
  not change, took 256 -> 328 s on the busier machine; wall 1,133 -> 1,139 s. 30 realistic development
  communities: all 810 output files byte-identical to 851b3c7 after each of the three commits.
- **The compiled pileup reader implements every `--strand-sites` rule** (user, 2026-11-27: "make a compiled version of
  one stranded reader"). Up to now it implemented `sum` only, so a cold build at the new default (`groups`) read the
  pileup with the Python pass; `auto` and `split` are covered too. A speed-up with identical outputs. The reader and
  the Python pass now write the same site-cache part files byte for byte: same rows, the rows of one position in
  site-id order in both (the Python pass wrote them in a hash order, so even under `sum` the files differed from the
  reader's while holding the same rows), and the same cut into part files (the reader ends its batches where the
  Python pass flushes after a text block). Cache format and key unchanged: existing caches stay valid. Measured
  (development; snapshot of 39c3705 with kernels built from it; one run each on a shared machine, not speed
  evidence):
  - realistic community s1 (1.6 GB pileup, 4 workers): pileup pass 19.9 s -> 5.9 s; largest process 1.86 -> 0.24
    GB, all processes 2.38 -> 0.66 GB; 16 of 16 part files byte-identical between the two; a full run gives all 24
    output files byte-identical to the stored Python-pass run.
  - ZymoFecal (39 GB BGZF pileup, 12 workers, cold; two runs): pileup pass 19.1 -> 6.0 and 5.9 min, whole run 40.2
    -> 27.3 and 24.4 min. All 24 output files byte-identical to the stored Python-pass run in both (p_unknown,
    temperature and tau identical); same 833,024,450 sites, 170,972,813 of them half. Memory (per-process samplers,
    second run against the Python-pass run): process memory does not go up. Summed anonymous memory of all processes
    peaks at 27.4 GiB in both, in the unit tables after the pass; inside the pass it is 10.9 GiB, against 20.5 GiB
    for the Python pass. Main-process high-water mark 21.0 GiB (21.3), largest worker 3.0 GiB (3.6; 1.6 GiB in the
    pass). The cgroup peak rises 35.8 -> 41.9 GiB (44.0 in the first run), and the rise is page cache only: inside
    the pass the cgroup holds 33.8 GiB of file pages and 7.6 GiB anon, against 19.1 and 16.5 GiB at the Python
    pass's peak. The faster reader takes the pileup in sooner than the kernel reclaims its pages. Page cache is
    reclaimable and gives way under a memory cap.
  - Test community: pass 1.4 s -> 1.2 s, part file identical.
- A test helper (`kernels_reference.compare_range`) compared the compiled reader with itself: `_run_range` takes the
  reader whenever it can. It now switches the reader off for the Python side.
- **polars must be >= 1.27 (was >= 1.2).** Before 1.27, `read_csv` took the number of columns from a block's first
  row: a pileup block whose first row is short (fewer than 12 fields) stopped the Python pileup pass with
  `OutOfBoundsError` instead of reading the row as a site without counts (dropped). Found by the lowest-versions
  job once the kernels came into the wheel (its pileup tests ran there for the first time). No change to results
  with polars 1.27 or later.

### Changed
- **Expected evidence against the unknown the posteriors use** (fix, contig-model review 2026-11-27). E
  (`expected_evidence`) was measured against the bins' community draw while, since `--unknown-prior unbinned`, the
  posteriors use the unbinned-genome model; it is now measured against that model. For unbinned contigs E at the best
  bin describes that bin, not the contig: the reverse direction (the unknown over the best bin, had the sites come
  from the unknown genome; the expectation is taken over the unknown's two states per group, unmethylated and
  methylated, weighted by its methylated share, not at its mean level, which lies between the states) is added as
  `expected_evidence_reverse`, and an unbinned contig is
  `no_methylation_evidence` only when both are below `--min-evidence`. Only `kept` / `unbinned` statuses can change;
  no flag, move, inclusion or estimate depends on it. Measured (development, 30 realistic communities, calibration
  seed 1): decision files byte-identical 30 of 30; 704 statuses change, all on contigs of at least 10x and 5 kb: 578
  contigs of genomes without a bin and 4 missing contigs `no_methylation_evidence` -> `unbinned`, 121 members and 1
  contaminant `kept` -> `no_methylation_evidence` (their bin cannot be told from the unbinned-genome model). E2
  413/418 -> 413/417, E3 675/785 -> 675/789 (denominators only). ZymoFecal: evidence step 105 -> 308 s.
- **Behaviour change that changes results: `--strand-sites groups` is the default (no half-sites)** (user ruling of
  2026-11-27, "1. Yes" to "Make 'no half-sites' the default?"). Up to 0.12.0 the two strands of every occurrence of a
  palindrome or complement pair were summed (`sum`); now they are summed only when both strands' bases are sites of
  the same motif groups (`groups`, above). `--strand-sites sum` gives the old sites and decisions exactly (a test
  checks it against the snapshot recorded before the change). Measured (development; snapshot of 9c55c5e with the
  kernels of the 0.12.0 wheel, `--seed 1`, pass criteria written first): on the 30 realistic development communities
  flag precision and recall are unchanged (413/420, 413/418), put-back recall 653 -> 675 of 785 (83.2% -> 86.0%),
  placement precision 913/926 -> 939/954 (98.6% -> 98.4%: wrong placements 13 -> 15, whole binless genomes in both
  arms). One pre-written criterion, "placement precision not lower", was missed by two contigs; the user made the
  mode the default with that known. ZymoFecal: 11.4% of the `sum` sites were summed across two motif groups and are
  now split; flags 88 -> 94, inclusions 314 -> 347, agreement with Hi-C at 10x and above unchanged for flags (7 right,
  1 wrong, 1 missed) and inclusions agreeing 23 of 25 -> 24 of 26.
  - **Site caches.** The cache key names the strand rule whenever it is not `sum`, so a cache written by 0.12.0 or
    earlier is never reused for `groups`: a run at the default rebuilds it in place (overwriting its sites), and the
    log and `epirefine cache check` say "inputs differ (strand_sites); the cache holds --strand-sites sum sites (the
    default up to 0.12.0): give --strand-sites sum to reuse it". A rerun of a `params.json` that records no strand
    rule (before 0.11.1) uses `sum`.
  - Tests: the golden snapshot is regenerated: no decision changes on the synthetic test community (status, new bin
    and best alternative identical for all 56 contigs; 48 rows change probabilities by up to 0.05, tau of one motif
    group inf -> 30), because `groups` splits 1,038 of its 38,595 occurrences (2.7%). The old snapshot is kept as
    `tests/data/golden_sum_*` and the 0.12.0 pins (option E, the relatives switch) run with `--strand-sites sum`.
- **Breaking (behaviour): calls only for contigs of at least 10x and 5 kb by default** (user decision of
  2026-11-26: the tool evaluates the contigs the benchmarks report on). `--min-contig-coverage` is now 10 (was 5) and
  `--min-contig-length` 5000 (was 1000); contigs below get no call (`low_coverage`, `too_short`) and stay where the
  binner put them. Fewer contigs get a call: on the 30 realistic development communities 3,261 of 17,877 judged
  contigs (287.8 Mb) lose their call, among them 116 flags (80 contaminant, 36 moved) and 75 inclusions; the contigs
  judged fall from 87.4% to 71.4% (95.1% -> 82.8% of the sequence). Coverage is the contig's own coverage in the
  sample run (median valid calls per motif site), as before.
- New `--estimate-min-coverage` and `--estimate-min-length` (default 5 and 1000, or the call gate if lower): which
  contigs the model learns from (calibration pieces, unbinned-genome prior, unknown share, contamination rate,
  regional weights). Up to now one gate did both; the split keeps every estimate unchanged when the call gate is
  raised: on the 30 realistic development communities the unknown share, contamination rate, temperature, tau, the
  unbinned-genome prior and the calibration tables are identical to the run with the old gates, and every contig of
  at least 10x and 5 kb gets the same call. `--min-contig-coverage 5 --min-contig-length 1000` reproduces the old
  behaviour byte for byte. `params.json` records `estimate_min_coverage`, `estimate_min_length` and
  `estimate_gate_used`; `p_contaminant` is empty for contigs without a call.
- **Method: a genome without a bin carries the motifs as often as the unbinned contigs do (`--unknown-prior unbinned`
  is the new default).** Up to 0.12.0 "a genome without a bin" was a random draw at the motif rates of the bins. Its
  own motifs are mostly not in the motif table (Nanomotif sees only the bins), so its contigs look unmethylated at the
  listed motifs and fit a bin with no or few motifs better than the draw: they were placed into that bin, and the
  share of unknown genomes was underestimated. Now the draw's rate per motif group is estimated from the unbinned
  contigs that get a decision (5 pseudo-contigs at the bins' rate, `--unknown-prior-strength`). The old model stays
  available as `--unknown-prior bins`. Not changed: flags (identical on the development communities measured so
  far), the calibration and its temperature (the change acts after the calibration; the calibration pieces are still
  scored with the bins' rates), the calibration guard, the 0.95 inclusion threshold for bins without detected
  methylation. `unbinned_prior.tsv` is now written on every run (not with `bins`); `params.json` records
  `unknown_prior`. Memory: the scoring step now reads every contig's row of the contig table (the path that
  `--unknown-prior unbinned` always used); the ZymoFecal peak is reported with the benchmark rows.
- Benchmark effect of this change alone (development data; 30 realistic communities, calibration seed 1, scorer of
  the rules D125-D127, contigs of at least 10x and 5 kb; e478ac7 against 0.12.0): flags unchanged (413/420, 413/418),
  placement precision 1,009/1,443 -> 913/926 (69.9% -> 98.6%; wrong placements 434 -> 13), put-back recall 725/785 ->
  653/785 (92.4% -> 83.2%), most of the loss in bins with little methylation. ZymoFecal at calibration seed 1
  (development): see the top of this section.
- Tests: the golden snapshot is regenerated for the new default (no label changes on the synthetic community;
  probabilities move by up to 0.004, `p_unknown` 0.4176 -> 0.4171); the pin of option E on the sister community
  (`tests/data/sisters_e_*`) is now checked on a run with `--unknown-prior bins`, the prior it was written with.

## 0.12.0 (2026-11-14): Breaking: one unknown-genome model by default (option E), options that lost removed; compiled kernels in the wheels

**Breaking.** The default model changed (the unknown-model switch is gone: option E, see Changed) and the options
that lost on the development benchmarks are removed from the command line (below). Decisions on metagenomes differ
from 0.11.1.

**Same outputs, timings.** The released code gives the same outputs as the runs judged during development: the
decision tables are byte-identical to those of the confirmed default model on ZymoFecal and on the small benchmark
suites, and identical at 4, 8 and 12 workers. Single runs (development data, compiled kernels, from the site cache):
ZymoFecal 744 / 797 / 841 s at 12 / 8 / 4 workers (main process 18.4-18.5 GiB; all processes 29.4 / 23.4 / 18.1 GiB);
fecal_inhouse 550 / 564 / 596 s (main process 13.4 GiB; all processes 23.2 / 19.5 / 14.8 GiB).

**Benchmark effect (all numbers development data; Nanomotif 1.3.0 motif table on ZymoFecal).**
- Monoculture training suite (`benchmarks/results.tsv`, mono_train_1..6, its standard motif tables): contaminants
  found 94.81% and flag precision 100% (both as 0.11.1), contigs put back 89.30% -> 89.55%, wrongly placed 2.0 per
  scenario (as 0.11.1), completeness after 98.29% -> 98.33%.
- ZymoFecal, calibration seed 1: 147 flags and 589 inclusions, against 147 flags and 503 inclusions in 0.11.1; no
  collapse (sentinel), Hi-C agreement of flags and inclusions unchanged in rate.
- Confirmation data (looked at once, for the final candidate against the 0.11.1-equivalent baseline, release/0.12
  before option E): ZymoFecal calibration seeds 4-10 keep the temperature (5.024), the 147 flags and the model in
  every seed, and 3 contigs change their decision between seeds, none of them with a call at P >= 0.99 (the
  baseline: 6, one at 0.9946). On the planted ZymoFecal scenarios s4-s8 (binned contigs hidden or swapped), hidden
  contigs returned to their bin rise from 52.4% to 56.3% (497 -> 534 of 949; 37 returned only by 0.12, none only by
  the baseline); swaps flagged (85.6%) and controls unchanged (99.15%) are equal. Inclusion precision and confident
  errors: see Known limitations.

### Breaking
**Options that lost are removed.** The command line no longer offers the options below. None was a default; each lost on the development benchmarks or
was a design that was tried and rejected (dev log U12, D63; the reason for each is in
`docs/development/method-notes.md` §7.6 and the dev log). At the defaults nothing changes: on the 15 development
scenarios of the small suites (monoculture training, ZymoOral, simulated look-alikes) every decision file is
byte-identical to the run before the removal. A command line that names one of them now fails with argparse's
usage error, and `epirefine rerun` of a `params.json` that used one at a non-default value stops with one line
naming it (the same option at its old default, as every 0.11.1 record holds, is accepted).
- `--calibration` with its sets (`default`, `legacy`, `consistent`, `coherent`) and features (`temper-then-mix`,
  `prior-averaged`, `prior-matched`, `conservative-temperature`, `full-test-b`, `unit-temperature`,
  `sites-temperature`, `common-tau`, `em-priors`, `tempered-bin-prior`, `deployed-unknown`). The 0.11.1 default
  (`default`: the relatives test's standard error over bins) is built in; the module-level switch of
  `tempered-bin-prior` is gone with it.
- `--robust-fit` (`damped`: no flag or inclusion changed on any development set).
- `--max-flagged-share` (withheld 8 of 12 correct flags in a merge stress set and fired in none of 42 merges). The
  `flagged_share` column and the `warning` column of `bin_evidence.tsv` stay; the warning
  `merged_bin_suspected_flags_not_applied` can no longer occur.
- `--tau-support` (`leave_bin_out`: no decision changed).
- `--unlisted-genome` and `--inclusion-support` (rejected inclusion designs: inclusion recall 89.3% -> 87.4% and
  58.4% on the training communities, development). `params.json` no longer has `unlisted_share`.
- `--regional-inclusion` (no benchmark gained an inclusion; on ZymoFecal it placed long contigs the contig-level
  model gives to an unknown genome).
- The calibration-core designs that lost (mission WP3): `--tau-select`, `--npmle-start`, `--relatives per-bin`,
  `--relatives slot` with `--slot-objective`, `--slot-test-b` and `--slot-kappa`; with them the report files
  `hidden_relative.tsv` and `calibration/relatives_by_bin.tsv` (written only by `per-bin` and `slot`) and the
  `params.json` keys `relatives_per_bin` and `relatives_slot`. The hidden diagnostic `--calibration-exclusion` too.
- `params.json` no longer holds the keys of these options (`calibration`, `calibration_features`, `robust_fit`,
  `max_flagged_share`, `tau_support`, `unlisted_genome`, `inclusion_support`, `regional_inclusion`, `tau_select`,
  `npmle_start`, `calibration_exclusion`, `slot_objective`, `slot_test_b`, `slot_kappa`) nor
  `unknown_model_deployed_check`. No column of any output table changed.
- Kept: `--relatives switch` (hidden, deprecated; the 0.11.1 path, for comparison with option E), now used
  automatically only with `--no-calibrate`; `--unknown-share`; the experimental `--temperature-law` and
  `--evidence-temperature`; and the rule variants not yet judged (`--regional-leave-out`, `--regional-withdraw`,
  `--regional-tempered`, `--gate-leave-out`, `--gate-unweighted`, `--eps-gated`, `--unknown-prior`,
  `--redundancy-order`, `--siteless-bin-guard`, and the site options).

### Changed
- **Method: the unknown-model switch is removed (new default, "option E").** Up to 0.11.1 EpiRefine chose, during
  calibration, between two models of a genome without a bin: a random draw from the community, or a relative of
  one of the bins, the latter kept when it beat the former by 2 standard errors over bins. That choice sat on a
  knife edge: on a fecal development sample (ZymoFecal, Nanomotif 1.3.0 motifs) the statistic was 0.4-1.9 SE on
  five sets of calibration pieces, and when the bins of the calibration were resampled it chose the relatives in
  2.5-20% of 200 resamples, every time with no or almost no inclusion (gate R4: 129-165 of 200 resamples kept the
  outcome). Now every run uses the community model (`--relatives community-only`, the default) and estimates the
  share of unbinned contigs from genomes without a bin at temperature 1 (`--unknown-share t1`, the default), where
  it does not rise with the temperature. With both, 200 of 200 resamples kept the outcome on each of the three
  development calibration sets (dev log D61-D63). The methylation-evidence check (`--min-evidence`) divides by the
  temperature of this community-only fit.
  Measured (development data): on ZymoFecal (calibration seeds 1-3) flags are unchanged (147), inclusions rise
  from 503 to 589 with the Hi-C agreement unchanged in rate, and the estimated unknown share falls from 0.69 to
  0.41; on the monoculture training set and ZymoOral every flag is unchanged and 2-3 more contigs per seed return to
  their own bin. On the simulated look-alikes (unbinned genomes that copy a bin's methylation) the change puts
  back 31% of the unbinned contigs of binned genomes (0.11.1: 0%), but also places 112 contigs of unbinned
  genomes into the bin of a same-methylome sister genome, and leaves 14-21% of contigs with no call: see Known
  limitations below and the FAQ.
- **Relatives statistic on every run.** The test the switch used is still computed and reported as a number, with
  no threshold: one log line (`relatives statistic: ...`) and `params.json` `relatives_statistic` (gain, standard
  error, their ratio `statistic`, and what the 0.11 switch would have chosen). Large positive values mean some
  calibration pieces are explained better by an unbinned relative of a bin than by a random community genome
  (development data: 4.4-5.4 on the simulated look-alikes, 0.4-1.9 on ZymoFecal). When the switch would have
  chosen the relatives, `params.json` also holds `unknown_model_forced`; the calibration tables (`summary.tsv`,
  `reliability.tsv`, `temperature_by_length.tsv`, `assignability.tsv`, `fragments.tsv`) and the log line `unknown
  model: ... -> used T` then describe the community-only fit the decisions use, and `fitted_temperature` is that
  fit's best temperature before the never-sharpen rule.
- `--relatives switch` (hidden, deprecated, for comparison only) restores the switch of 0.11.1 and, unless
  `--unknown-share` is given, its share estimate at the deployed temperature: it reproduces 0.11.1. A run with
  `--no-calibrate` uses it when `--relatives` is not given, and says so in the log. `params.json` records the
  `relatives` and `unknown_share` actually used; `epirefine rerun` of a `params.json` written before 0.12 uses the
  switch.
- **Guard for calibrations without a usable temperature.** When the calibrated temperature ends at the cap of the
  grid (20), the calibration pieces were not predicted better by any temperature the grid allows, and the fit
  says nothing about how far the scores can be trusted. Such a run now makes no call (no flag, inclusion or move;
  the posteriors are still written, for inspection only; `include_contigs.tsv` lists no candidate), writes one log line `WARNING: calibration guard: ...`
  and records `params.json` `calibration_guard` (`fired`, `reason`, `temperature`, `cap`, the numbers of
  calibration pieces and of test-B pieces, `fallback`). `--temperature` bypasses it. With the experimental
  `--temperature-law sites` it checks the law instead (its temperature at 1,000 sites at the law's cap, 100), since
  the decisions then use the law's temperature, not the grid's. It is checked on the default
  path only (not with the deprecated `--relatives switch`). Measured (development data): it fires on none of the
  normal development runs (temperature at most 5.9 on the monoculture training set, ZymoOral, the simulated
  look-alikes, ZymoFecal and its 600 bin resamples, fecal_inhouse) and on 3 of the 653 stress-set-2 runs that
  finish (every
  other one has a temperature of at most 1.7), all three of which made no call under option E anyway; decisions
  are unchanged everywhere. The number of calibration pieces does not trigger it: from a single piece the
  calibration usually lands at temperature 1.08 and the calls are right.
- **Compiled kernels by default (U5, D73).** The wheels for Linux (manylinux2014 x86_64 and aarch64, musllinux_1_2
  x86_64) and macOS (arm64, x86_64) now carry the compiled kernels (pileup reader, motif scan, model kernels; the
  Rust code is in `rust/`, the module `epirefine._kernels`), and EpiRefine uses them unless `EPIREFINE_RS=0`. They
  were a separate, unpublished package (`epirefine-rs`) before; no new dependency is added. Every other platform
  gets a pure wheel of the same version and runs the numpy code, which takes the same decisions (slower), with one
  warning line. The log's third line and `params.json` (`kernels`: `available`, `used`, `reason`, `commit`,
  `cpu_path`, and per kernel the calls on each path, `ran`) say which code ran; the choice is made once per run and
  handed to the worker processes, and a worker that loads another build stops the run. A separately installed `epirefine_rs` is no longer used. Building from source
  (the sdist, or an editable install) needs Rust and a C compiler. Byte identity against 0.12 development with the
  separate kernels: see the branch's build log.
- **Large tables on disk.** On large samples the contig tables (5.9 GiB on ZymoFecal) are written to a temporary
  file as they are built and read back in row batches, and the chunk tables' temporary file is written back to disk
  in the background with its pages dropped, so neither sits in memory under the run's peaks. A run needs free space
  for both files (about 12 GB on ZymoFecal), removed when it ends. A disk error while writing them stops the run with
  one line. Outputs are byte-identical to the tables in memory (development: synthetic tests, monoculture training
  suite, ZymoOral and look-alikes). Details: `docs/development/scalability.md`, section 7.

### Added
- `--temp-dir DIR`: the folder of those temporary files (default: the output folder; created if missing; checked at
  the start). The log warns when it is on tmpfs or ramfs, where the files take memory. `--tables-in-memory` keeps
  the tables in memory as before 0.12 (about 6 GiB more memory on ZymoFecal, no disk wait, the same outputs). Both
  are recorded in `params.json` and replayed by `epirefine rerun` (which takes its own `--temp-dir`).
- `--calibration-seed` (default: the value of `--seed`): draws the calibration pieces and nothing else. The
  motif-grouping sample and the calibration pieces now have their own random generators; up to 0.11.1 one generator
  drew both, so another `--seed` also changed the motif grouping and, on an assembly larger than the grouping sample
  (`--group-sample-mb`, 50 Mb), rebuilt the site cache (hours on a large pileup). At the default the grouping and
  the pieces are exactly those of 0.11.1 (tested against stored 0.11.1 draws, and on ZymoFecal's two motif tables
  against the groups of their site caches), so no decision changes. `params.json` records `calibration_seed`.
- `params.json` records the code and where it ran: `commit` (from git, `EPIREFINE_COMMIT` or a `COMMIT` file),
  `libraries`, `kernels` (available, used, reason, build commit, CPU path, build hash), `threads` and `seeds`. `epirefine rerun --params
  params.json --out DIR` repeats a run from it (tested: same decisions).
- Input checks with one-line errors: a contig listed in two bins (it was silently put in the last one), a
  contig-bin table with its columns swapped, a motif table without the needed columns (names the missing ones).
  Bins none of whose contigs are in the assembly are named in the log. Every development input (monoculture,
  ZymoOral, simulated, ZymoFecal, fecal_inhouse contig-bin tables) passes as before.
- `epirefine cache check`: says whether a run with given inputs would reuse a cache ("reused") or rebuild it
  ("would rebuild", with the reason), without the pass over the pileup.

### Fixed
- **Site-cache key.** The manifest now has a format number (2) and a content fingerprint of the assembly and the
  pileup (SHA-256 of three 1 MiB blocks: start, middle, end; files up to 16 MiB whole). A pileup replaced by one of
  the same size and modification time was reused with the old sites; it is now rebuilt (the strict expected failure
  in `tests/test_cache.py` is fixed). A cache whose part files are missing is rebuilt instead of failing later.
  Caches written before 0.12 (format 1) stay valid: they are reused on path, size and time as before, and
  `epirefine cache upgrade` adds the fingerprints, reading only the blocks.
- **Lock on the cache directory.** Two runs no longer write one cache at once: a run that rebuilds the cache holds
  an exclusive lock, runs that read it a shared one, so readers do not wait for each other.
- **Tests and the benchmark suite at the lowest allowed dependency versions.** The thread test of `host_profiles`
  compares with the package's own logsumexp (scipy before 1.15 differs in the last bits, up to 5.7e-14); the
  benchmark suite's summary keeps the left order without `join(maintain_order=...)`, which polars 1.2.1 lacks; the
  batch test compares the log terms with an absolute tolerance of 1e-12 (two batch shapes differ by up to 4.4e-16
  in 7 of 73,728 cells; runs use one fixed batch size). Test and tooling changes only: the small suites are
  byte-identical (345 of 345 tables, development data).
- **Worker peak memory.** `peak_rss_worker_gb` in `params.json` (and the last log line) reported the main
  process's peak at the moment the first worker pool started (a spawned worker inherits that high-water mark):
  13.4 GB on ZymoFecal at 12 workers (development) was never a worker's size. Each worker pool now reads its live
  workers' own peak (VmHWM) before it closes, and the largest is reported. Only run fields of `params.json`
  change; decisions and every output table are untouched.

### Documentation
- The docs describe the released model (option E with the calibration guard): the method notes
  (`docs/development/method-notes.md`) are rewritten for bin refinement and the code of 0.12 (the unknown genome,
  the 31-point temperature grid and its step as a stated limitation, the evidence check and what a no call means,
  the look-alike limitation, the relatives statistic, the guard); `how-it-works.md`, the FAQ and the README follow.
  `outputs.md` documents every output file, every column (the eleven calibration tables included) and every
  `params.json` key the code writes, and defines "5x" as the code computes it (median valid calls per motif site,
  both strands summed at two-strand sites); `usage.md` lists every option of `--help`; `tests/test_docs.py` keeps
  both complete. The README and FAQ call the monoculture test and validation communities spent, not held-out.
- `CITATION.cff` (no DOI yet).
- A small synthetic example dataset, `tests/data/example_community` (1.6 MB; the golden-snapshot community of the
  tests), with a section in `getting-started.md` and a test that runs it end to end (about 5 s on one core).
- README and docs checked against this version: install text (kernels in the wheels, pure fallback, no
  Bioconda package yet), Nanomotif 1.3.0 as the motif source, versions named for every quoted number, the
  confirmation and stress limitations in the FAQ, `docs/development/scalability.md` section 8 on the kernels.

### Known limitations
- **Unbinned genomes with a bin's methylation.** Contigs from a genome that has no bin but has the same, or nearly
  the same, methylation as a binned genome (a strain or close sister that methylates the same motifs) are placed
  into that genome's bin. Methylation cannot tell the two apart; with the switch of 0.11.1 such samples usually
  got no inclusions at all. On such samples the temperature also rises (simulated look-alikes: 3.7-4.3 against 1.3
  under 0.11.1), and because the evidence check is evidence / T < `--min-evidence`, more short contigs get no call
  (about 12-35% of the contigs, depending on where the temperature lands: look-alike set s1 has 245, 396 and 619 no
  calls at T 3.7, 4.3 and 5.0 of its 1,849 contigs; development data). A no call never changes a bin: the status is
  written last, and flags, inclusions and the refined bins do not depend on it. A large relatives statistic warns
  of such a sample.
- **A calibration at the temperature cap gives no calls.** When the temperature of the calibration ends at the cap
  of the grid (20), the guard above withholds every call. On development data this happened only on stress samples
  of two bins with a single calibration piece without usable sites (or a confidently wrong one) or with half of the
  methylation knocked out. On such a sample a fixed temperature (`--temperature`) can still give calls, but they
  are not calibrated: on one development stress run, `--temperature 1` placed 25 contigs, one of them wrongly.
- **Planted confirmation scenarios: one contig each behind a lower inclusion precision and two more confident
  errors** (development data, planted ZymoFecal scenarios s4-s8, against the 0.11.1-equivalent baseline). Inclusion
  precision is 95.018% (534 of 562) against 95.029% (497 of 523), lower by 0.011 points, because one contig,
  m2_u19042189ctg (56 kb), is placed in a wrong bin twice (s6, s7, P 0.974 and 0.976), where the baseline leaves it
  unbinned. Wrong placements at P >= 0.99 are 30 against 28, because one contig, m2_u10058973ctg (145 kb), is placed
  in the same wrong bin at P 0.9961 (s6) and 0.9966 (s8), where the baseline makes the same placement at 0.984-0.985.
  For both contigs the planted truth is contradicted by the unplanted runs: every unplanted run of both versions
  flags m2_u19042189ctg as a contaminant of its own bin (P 1.0) and moves m2_u10058973ctg to that bin. Hi-C has no
  verdict on either; on the Hi-C-confirmed hidden contigs inclusion precision is 100% for both versions. The gate
  as written ("not lower than baseline") is missed literally; the user accepted option E knowing this (dev log D76).
- **The temperature grid has steps.** The calibration chooses the temperature on a 31-point grid. When the bins of
  the calibration are resampled (ZymoFecal tuning seeds, development data), about 1 resample in 6 lands one grid
  step away, which moves about 17-19% of the inclusions. A continuous temperature search was tried and is not part
  of 0.12.0 (it changed the look-alike results beyond their allowed spread; dev log D75).
- `params.json` `kernels.ran` counts calls without a lock. On the usual (GIL) Python builds no count is lost; on a
  free-threaded build (3.13t and later, which installs the pure wheel) concurrent counts from threads can be lost,
  so the numbers may be low there. Decisions are not affected.
- The site cache does not record which code built it (compiled reader or Python pass). The site rows are the same
  integers on both paths, but a run that reuses a cache shows no pileup-reader calls in `kernels.ran`, and nothing
  says which path built the cache.
- **Stress runs that do not finish.** On stress set 2 (690 runs on development genomes, replicate seeds 101-103
  included), 37 runs stop with the error "no calibration fragments", with and without the guard, the same 37 as
  under 0.10.1. All 37 are grid runs whose contigs are 1-2 kb pieces: the error says that no calibration piece
  could be cut from the bins; nothing beyond that message was examined. The other 653 finish; the guard fires on
  3 of them (above).
- **Timings.** 0.12.0 has no wall-time target (dev log D80: the 600 s target on ZymoFecal at 12 workers is not a
  gate for this version). The timings above (ZymoFecal and fecal_inhouse at 4, 8 and 12 workers)
  are single runs, not medians of three (dev log D78, D79), and are stated as such.

## 0.11.1 (2026-11-12): the unknown-genome model no longer absorbs every unbinned contig

0.11.0 was never published; this is the first published version of the 0.11 series.

### Fixed
- **Inclusion collapse with some motif tables.** With a Nanomotif 1.3.0 motif table on a fecal metagenome
  (ZymoFecal, 34,878 contigs, 490 bins), calibration chose the unknown-genome model with relatives of the bins at a
  low temperature, the estimated share of unbinned contigs without a bin ran to 1 and no unbinned contig was
  included (0.10.1, 0.10.2 and 0.11.0; with a Nanomotif 1.1.3 table the same code included 485). The test that keeps
  the relatives model only when it beats the community-only model by 2 standard errors took its standard error from a
  bootstrap over single calibration pieces. The evidence for relatives comes from sibling pairs of bins (5 of 213
  bins held 44% of it), so the pieces are not independent: the gain 0.142 was 2.9 standard errors over pieces but 1.8
  over bins. The standard error is now taken over bins (calibration feature `bin-parsimony`, the default;
  `--calibration legacy` is the rule of 0.10 and 0.11.0).
  - ZymoFecal, Nanomotif 1.3.0 table: 0 -> 503 inclusions, flags 150 -> 147, contigs moved to another bin 0 -> 18,
    share without a bin 1.000 -> 0.688; six sets of calibration pieces give 503-515 inclusions and the same 147
    flags; with calibration pieces up to 500 kb 501 inclusions. Against Hi-C at >= 10x: 7 of 8 judged flags and 24 of
    26 judged inclusions agree. Nanomotif 1.1.3 table: every decision file identical to 0.11.0 (485 inclusions).
  - Six monoculture training communities, six ZymoOral scenarios and three simulated look-alike communities
    (where the relatives model stays, at 5.0-5.4 standard errors over bins): every benchmark metric identical to
    0.11.0.
  - Known limit: on ZymoFecal the choice rests on a narrow margin (0.9-1.9 standard errors over bins against the
    limit of 2, on five draws of the calibration pieces), and 16 inclusions depend on which calibration pieces are
    drawn. Flags do not.
- The 0.11.0 entry below says that flagged and included contigs were identical on ZymoFecal throughout the speed
  work; those runs made no inclusion at all (the collapse above), so the inclusion path was first checked on a
  metagenome with this version.

### Added (options, off by default)
- `--calibration ...,tempered-bin-prior`: the uniform prior over bins is tempered with the evidence (each bin costs
  log(H) / T instead of log(H)), so the estimated share of unbinned contigs without a bin no longer rises with the
  temperature (ZymoFecal, community-only model: 0.41 at T 1, 0.69 at T 5, 0.94 at T 10 without it). Benchmarks with
  it on: no new false flag or wrong placement, contigs put back 89.3 -> 90.4% on the training communities. On
  ZymoFecal it makes calibration choose the relatives model decisively (gain 1.59 +- 0.15 over bins) and the run then
  includes 1 contig: not a default.
- `--calibration ...,deployed-unknown`: compares the two unknown models at the share each would be deployed with.
  Restores inclusion on ZymoFecal (503) but also replaces the relatives model on the simulated look-alikes (wrongly
  placed contigs 2 -> 19): not a default.

### Documentation (branch docs/review-accuracy)
- README and `docs/`: benchmark figures now say which data they come from. Held-out monoculture communities: 311 of
  316 flags (98.4%) and 1,096 of 1,180 placements (92.9%; validation set 89.6%) right; the development figures
  (every flag right) are labelled as such. The comparison with Nanomotif's refinement is removed.
- Corrected claims without a measurement behind them: "calibrated" probabilities (long contigs remain overconfident),
  methylation "independent of composition and coverage", plasmids and phages methylated "alike" (binned ones can be
  flagged), contaminated bins "handled" (one-motif merges are mostly missed), motifs no bin methylates "harmless",
  a high `p_unknown` as "the right answer", Hi-C precision below 5x (4 of 41, 9.8%, replaces 12.5%), the share of
  contigs without a decision, time and memory per version.
- FAQ: new "Known limitations" section, including the inclusion collapse with some motif tables
  (`p_unknown=1.000`, 0 inclusions) and how to recognise it in the log.

### Benchmarks
- `monoculture_sets.py`: an isolate's piece cuts are seeded by the SHA-256 of its name instead of Python's salted
  `hash()`, so they no longer depend on `PYTHONHASHSEED`. The stored sets cannot be regenerated from code; their cuts
  are kept as data (see the module docstring).
- `benchmark_suite.py`: every row records the version the runs report, the motif table's md5 and the calibration's
  choices (`unknown_lam`, temperature and `p_unknown` ranges), as columns appended to older record files.

**Benchmark effect:** mono-train identical to 0.11.0 (contaminants found 0.948, flag precision 1.000, put back 0.893,
wrongly placed 2.0 per scenario).

## 0.11.0 (2026-11-11): performance and robustness; model options are opt-in

**Results are those of 0.10.2.** A run without new options adds and removes the same contigs. Checked on the six
monoculture training scenarios (`new_contig_bin.tsv`, `decontaminated_contig_bin.tsv` and `bin_contamination.tsv`
byte-identical to 0.10.2; `contig_decisions.tsv` and `include_contigs.tsv` identical except the two label changes
below). The ZymoFecal comparison is recorded in the dev log (`proposals/2026-11-11/release_0.11_integration.md`).

### Performance (outputs unchanged)
- Scoring keeps the marginal tables of binned contigs only and bounds the [contigs x bins] work arrays (synthetic
  60,000 x 300 x 64: peak 13.9 -> 6.2 GB, 35.7 -> 18.6 s); the refinement and posterior tables are built in place;
  calibration holds one model's chunk tables at a time; evidence tables are reduced in blocks (synthetic: peak
  4.95 -> 1.30 GB); unit tables keep the expectation table per worker, take results as they complete, and size
  their batches by the number of motif groups.
- Pileup pass: BGZF ranges are inflated block by block with CRC and length checks (inflate 2.4x faster than
  `gzip.GzipFile`); a contig spanning many blocks is joined once; contig names, modification codes and strand
  are read as text (a contig named with digits, or a block of 4mC rows only, no longer fails).
- `logsumexp` without scipy's array-API layer (299 -> 111 us per call, bit-identical); no process pool for small
  detection fits.
- Optional compiled pileup reader: when the package `epirefine-rs` can be imported, the pileup pass uses its
  reader; `EPIREFINE_RS=0` switches it off. Not a dependency; the Python pass is the reference and the fallback,
  and is used for any site option the reader does not implement. mono_train_1 (5.5 GB pileup, 4 workers, warm
  file cache): pileup pass 16 s -> 3.4 s, largest worker 0.79 -> 0.62 GB, all outputs byte-identical.
- Six training scenarios on 4 cores (site caches reused, shared machine, one run each): 508 s -> 218 s in total, peak memory
  0.58-1.01 GB -> 0.63-0.98 GB.
- Heavy steps of large samples (`perf/heavy-steps`): unit tables from packed integer keys; calibration and final
  scoring run their leave-one-out loops in batches on threads and reuse the marginal-table buffer between fits;
  the per-group tau marginal in one pass; contig evidence scores each contig against its own bin only, in batches;
  two-state share, host profiles and the motif scan of the grouping step on threads; the site cache is read ahead
  during motif grouping; threads and workers follow the CPU affinity of the process. With `epirefine-rs`, the
  model fits and the grouping scan also use compiled kernels (optional as before; `EPIREFINE_RS=0` switches all
  of them off). ZymoFecal (34,878 contigs, 490 bins, 710 motif groups; site cache reused, 12 workers, kernels on,
  idle machine): 4,785 s -> 810 s, main-process peak 31.8 -> 25.5 GB; flagged and included contigs, tau and
  temperature identical. Without the kernels the tables are equal as written on the training scenarios; with them
  a few printed `expected_evidence` values of a large sample differ in the fourth decimal.
- Six training scenarios after this work (4 workers, site caches reused): 15.9 s per scenario on average
  (36.7 s in 0.10.1), peak 0.87 GB.

### Robustness
- Inputs are checked before the assembly is read, with messages that name the problem: a missing, empty or
  wrongly compressed file, an unknown `mod_type`, a contig-bin table or a pileup that matches no contig; contig-bin
  rows naming contigs absent from the assembly are counted in the log; a repeated contig name in the assembly is
  an error.
- The site cache's manifest is deleted before a rebuild starts, so an interrupted rebuild is never reused.
- A run with one bin skips contamination detection with a warning instead of writing NaN.
- `params.json` is strict JSON (an infinite `tau` is `"inf"`) with the version, command line, inputs, seed and
  every option; it is written when the run starts and completed at the end.
- The log starts with the version and the inputs and carries peak memory on every line; errors go to the progress
  stream; a source checkout reports the version of its own `pyproject.toml`; `--help` shows defaults in option
  groups.
- **Label changes (no contig is added or removed differently):** a flagged contig whose move to another bin is
  dropped as redundant keeps status `contaminant` (was `redundant`), and `include_contigs.tsv` marks candidates
  dropped by the redundancy check `dropped_redundant`.
- New report columns and files, none of which changes a decision: `bin_evidence.tsv` gains `robust_fit`,
  `flagged_share`, `two_state_share`, `two_state_group` and `warning` (a warning never withholds a flag);
  `motif_noise.tsv` gains `off_bin_share`; `calibration/false_flag_rate.tsv` and
  `calibration/reliability_deployed.tsv` are new.

### Tests and tooling
- Tests 39 -> 169 (plus 2 expected failures that state what is not supported: contamination detection with one
  bin, and a pileup replaced by one of the same size and modification time): a synthetic community with
  end-to-end, golden-snapshot, invariance (workers, cache state, BGZF, row order), cache and edge-case tests, the
  production site path, the calibration features, the rule options, and the compiled reader against the Python
  pass.
- Evidence tooling: `benchmarks/run_evidence.py` (trivial baselines, harder planted contamination, rule ablations,
  per-contig metrics with fixed denominators).
- Benchmark suite: `--extra-args`, `--workers`, `--label`, and per-scenario `args` in a suite file.

### Model options: opt-in, not validated
Each is off by default and reproduces 0.10.2 when left alone. They were measured on development data only
(monoculture training communities and sets built from them); none has been confirmed on a metagenome or on
held-out data. Numbers and verdicts: dev log, `proposals/2026-11-10/` and
`proposals/2026-11-11/release_0.11_integration.md`.
- Sites: `--shared-sites motif`, `--complement-pairs position | separate`, `--strand-sites auto | split`,
  `--noise-max-off-share`.
- Calibration: `--calibration` with `consistent`, `coherent`, or single features (`temper-then-mix`,
  `prior-averaged`, `prior-matched`, `conservative-temperature`, `full-test-b`, `unit-temperature`,
  `sites-temperature`, `common-tau`, `em-priors`).
- Rules: `--redundancy-order sequential`, `--unknown-prior unbinned` (`--unknown-prior-strength`),
  `--robust-fit damped`, `--max-flagged-share` below 1, `--siteless-bin-guard`, `--regional-leave-out`,
  `--regional-withdraw`, `--regional-tempered`, `--gate-leave-out`, `--gate-unweighted`, `--eps-gated`,
  `--tau-support leave_bin_out`, `--unlisted-genome`, `--inclusion-support`; `--two-state-warning` sets the level
  of the bin warning.

**Benchmark effect:** accuracy unchanged by construction (mono-train: contaminants found 0.948, precision 1, put
back 0.893, as 0.10.2). No benchmark row is recorded with this entry; it is added when the release is made.

## 0.10.2 (2026-11-10): no machine paths in the repository

No change to results.
- `benchmarks/benchmark_suite.py` and `benchmarks/monoculture_sets.py` take the data root from `--data-root` or
  `EPIREFINE_DATA` and the dev log from `--devlog` or `EPIREFINE_DEVLOG`, and stop with a clear message when neither
  is given; no tracked file names a location on the development server any more.
- `benchmarks/suite_monocultures.json` holds paths relative to the data root (`root` key); absolute entries still work.
- `CLAUDE.md`, `.gitignore` and the developer notes describe locations by environment variable.
- Two tests for the suite loader.

**Benchmark effect:** none (no package code changed).

## 0.10.1 (2026-11-02): user documentation

No change to results.
- README rewritten for new users: install, a quick start with the four inputs, what the outputs mean, a
  documentation map, and when to trust the results.
- New user guides in `docs/`: `getting-started.md` (from reads to refined bins, with tested commands),
  `usage.md` (every option grouped, with defaults and when to change them), `outputs.md` (every file and column),
  `how-it-works.md` (the model in plain terms) and `faq.md` (common questions and errors), indexed in
  `docs/README.md`.
- Developer notes moved to `docs/development/` (`method-notes.md`, `scalability.md`); the method notes are marked as
  notes on the predecessor model.
- `Documentation` link in the package metadata.

**Benchmark effect:** none (no package code changed).

## 0.10.0 (2026-11-02): first public release (PyPI, Bioconda)

No change to results.
- Packaging: MIT licence (`LICENSE`), author and project metadata, classifiers for Python 3.10-3.15, README
  usable on PyPI (absolute links; `pip install epirefine`). The source distribution carries the package, tests,
  docs and changelog.
- `.github/workflows/release.yml`: on a version tag, checks the tag against the package version, builds and checks
  the sdist and wheel, tests the installed wheel, publishes to TestPyPI and PyPI with trusted publishing, and
  creates a GitHub release.
- `tests/test_evaluate.py` skips when the repository's `benchmarks/` is not there (as in the sdist).
- `dev/hooks/install.sh` sets `core.hooksPath` instead of a symlink in `.git/hooks`, which failed in worktrees.
- README: a known limitation was out of date (sites shared by motif groups count in the most specific group; they
  are not dropped).

**Benchmark effect:** none (no package code changed).

## 0.9.2 (2026-11-02): tests on GitHub for every supported Python

No change to results.
- `.github/workflows/tests.yml`: the unit tests run on every push, tag and pull request, on Python 3.10, 3.11,
  3.12, 3.13, 3.14 and 3.15, and once with the lowest dependency versions `pyproject.toml` allows.
- Fix: polars must be >= 1.2 (was >= 1.0). EpiRefine reads pileups with `read_csv(infer_schema=False)`, which
  polars 1.0 and 1.1 don't have; with them pileup parsing failed (2 tests). Found by the lowest-versions job.

**Benchmark effect:** none (no code change). All 35 tests pass locally on Python 3.10-3.15 and on
numpy 1.26.0 / scipy 1.11.1 / polars 1.2.1.

## 0.9.1 (2026-11-02): the repository holds only the tool

No change to the epirefine package or its outputs.
- `workflow/`, `hic/` and the benchmarks other than the monocultures (ZymoOral pieces, simulated
  look-alikes, chimeras, simulator, truth tables, Nanomotif comparison, threshold sweeps) moved to a
  separate repository that calls the tool (`epirefine_workflow`; their history up to here stays in this one).
- `benchmarks/benchmark_suite.py` runs the monoculture benchmark by default and appends a summary per
  version to `benchmarks/results.tsv` in the repository (seeded with the released versions 0.6.1, 0.7.2, 0.9.0).

**Benchmark effect:** none; mono-train identical to 0.9.0 (0.948 / 1.000 / 0.893 / 2.0).

## 0.9.0 (2026-11-02): renamed to EpiRefine

Breaking (name only; no model or result change).
- The tool is now **EpiRefine** (*epi*genetics + *refine*; formerly pbinner): package `epirefine`
  (`src/epirefine/`), command `epirefine` (`epirefine run`, `epirefine --version`). The `pbinner` command is gone.
- Output: the `method` column of the Nanomotif-compatible `bin_contamination.tsv` and
  `include_contigs.tsv` now says `epirefine`. Columns and every other value are unchanged.
- Workflow: the method is called `epirefine` (output folder `<sample>/epirefine/`, config keys `epirefine`,
  `epirefine_extra`); `benchmarks/compare_nanomotif.py --epirefine`. Data and cache folders on disk keep
  their old names.

**Benchmark effect:** none; every benchmark identical to 0.8.0 (mono-train 0.948 / 1.000 / 0.893 / 2.0;
ZymoOral 5-150 kb, 2-30 kb and the simulated look-alikes unchanged). Outputs byte-identical except the `method` value.

## 0.8.0 (2026-10-29): regional inclusion off by default

Changes default results and adds a CLI flag.
- Long unbinned contigs are no longer included from their 50 kb windows (the regional model) when
  the whole contig doesn't support the bin. `--regional-inclusion` turns it back on (experimental).
  Regional flagging of long binned contigs ("mixed") is unchanged.
- Why (dev log D40): no benchmark gains an inclusion from it. On ZymoFecal it added 69 inclusions
  (24.5 Mb); for 58 the whole-contig model's best explanation is "unknown" (P 0.54-1, 42 above 0.99).

**Benchmark effect:** none; every scenario is identical to 0.7.2 (mono-train, ZymoOral 5-150 kb and
2-30 kb, simulated look-alikes, chimeras).
**ZymoFecal:**
- inclusions 554 -> 485;
- strict Hi-C (>= 10x): flags 6/1/2 (TP/FP/FN) unchanged; inclusions 24 right / 2 wrong -> 23 / 1;
- peak memory 44.1 -> 40.9 GB.

## 0.7.2 (2026-10-28): monoculture benchmark sets (benchmarks/ and workflow/ only)

No change to the pbinner package.
- `benchmarks/monoculture_sets.py` builds synthetic communities from 40 isolates sequenced one at a
  time (so every read's origin is known):
  - genus-level split into training (6 communities), test (3) and validation (3);
  - 8 isolates per community;
  - pileups thinned to 3-60x;
  - assemblies cut into 2-100 kb pieces;
  - errors planted with the standard generator.
- `workflow/monocultures.smk` makes the missing modkit pileups and Nanomotif motifs.
- `benchmarks/suite_monocultures.json` lists the scenarios. Test and validation communities are held
  out for the final estimate.

**Benchmark effect:** none (no package change).

## 0.7.1 (2026-10-28): Hi-C membership by contact density (hic/ only)

No change to the pbinner package. `hic/density.py` calls contig membership from Hi-C contact density
relative to the bin's own internal density (ProxiMeta-style ratio):
- **member:** ratio >= 0.1, >= 5 links, to >= 2 of the bin's other contigs.
- **foreign:** another eligible bin is clearly preferred.
- **not linked:** own-bin contacts improbably few for a member: below the 1% quantile of a
  beta-binomial with the bin's pooled own-contact share and an over-dispersion fitted in-sample
  (ZymoFecal rho 0.28).
- Placed / not placed for unbinned contigs.

ZymoFecal, full library (416 M read pairs), binned contigs: 4,062 members, 10 foreign, 178 not
linked, 2,121 undetermined. The earlier calls had 5,047 members and 230 not linked.
**Benchmark effect:** none (no package change).

## 0.7.0 (2026-10-28): coverage cutoff, motif groups, regional model, and new statuses and columns

**Breaking for downstream parsers:** `contig_decisions.tsv` gains statuses `low_coverage`, `too_short`,
`no_methylation_evidence` and `mixed`, and columns `expected_evidence`, `coverage`,
`p_regional_foreign`, `p_regional_mixed`, `foreign_segments` and `segment_bins`. A new file,
`bin_evidence.tsv`, is written. The Nanomotif-compatible files keep their columns.

Model and decisions:
- **No decision below 5x** median coverage at motif sites, counted per strand (status `low_coverage`,
  `--min-contig-coverage`), or below 1 kb (status `too_short`, `--min-contig-length`).
- **Status `no_methylation_evidence`** for contigs whose sites cannot show where they belong
  (expected log Bayes factor below 3 against a random community genome).
- **Motif groups:** motifs are merged only when their sites are near-identical (Jaccard >= 0.9), and
  shared positions go to the most specific group. ZymoFecal: 952 motifs, 713 groups.
- **Noise filter:** groups whose sites show intermediate calls in >= 20% of bins are dropped
  (ZymoFecal: 8 4mC groups on CCNGG-type contexts). `--no-motif-noise-filter` turns it off.
- **Group weights:** variants of one methyltransferase share one group's weight (ZymoFecal: 81
  groups in 16 clusters). `--no-group-weights` turns them off.
- **Unknown-genome model:** community-only unless relatives fit significantly better (paired
  bootstrap); the per-group swap probability is capped at 0.05.
- **Thresholds:** flags need a methylome difference >= 0.4, and inclusion needs P >= 0.9, or >= 0.95
  for bins with no detected methylation (`--include-threshold-unmethylated`).
- **Regional model:** long binned contigs are judged along their length (member / foreign / mixed,
  a two-state chain over 50 kb chunks). Flags better explained as mixed are withdrawn, and the
  contig is reported with its foreign segments and a segment map. Long unbinned contigs are scored
  in windows, with inclusion tied to the model's share of genomes without a bin.
  `--no-regional-model` turns it off.
- Evidence pass: cache parts run serially, and the expectation table is shared (fixes a heap
  corruption from oversubscribed OpenBLAS threads on ZymoFecal).
- Benchmarks leave undecided contigs out of the metrics and count them separately. New chimera
  benchmark: `benchmarks/chimera_sets.py`, `benchmarks/evaluate_regional.py`.

**Benchmark effect** (39ab5ae, decided contigs; flag precision 1.00 on every benchmark):
- Monocultures: contaminants found 0.948, put back 0.893, 2.0 wrong placements per scenario.
- ZymoOral 5-150 kb: 1.000 / 0.927. ZymoOral 2-30 kb: 0.996 / 0.876.
- Simulated look-alikes: 0.967 found; nothing included.
- Chimeras: 33 of 40 reported as mixed instead of flagged; 20 of 20 long contaminants flagged.

**ZymoFecal against the strict full-library Hi-C (contigs >= 10x):**
- Flag precision 0.40 → 0.86 and recall 0.75 → 0.75 (TP/FP/FN 6/9/2 → 6/1/2) against the 0.6.1 candidate settings.
- Inclusions in the Hi-C bin: 24 of 26.
- Run: 86 min, 44 GB, 4 workers.

## 0.6.1 (2026-10-26): Hi-C validation of refinement (workflow and hic/ only)

No change to the pbinner package. Workflow and `hic/`:
- **Strict Hi-C calls.** Pairs need MAPQ >= 20 on both reads (`hic_mapq`; chromap's Hi-C preset
  used 1) and the `.pairs` file is kept. A contig's Hi-C bin is the bin with most contacts; a call
  is confident only with >= 20 contacts, >= 80% of the contig's contacts to bins, >= 3 distinct
  partner contigs, >= 10 contacts without its strongest partner, and P(random ligation) <= 1e-6.
  On ZymoFecal contigs of CheckM2 high-quality bins: 0 of 139 called to another bin (the earlier
  rule: 33 of 343, nearly all resting on a single partner contig).
- `contacts.py` counting and calling are separate steps (rules `hic_pairs`, `hic_contacts`).
- New analyses: `refine.py` (Hi-C-only refinement as a CheckM2 reference), `nonredundant.py`,
  `bin_quality.py`, `marker_visibility.py` (can CheckM2 see Hi-C-foreign contigs?),
  `within_vs_outside.py` (contacts inside vs outside the bin), `probability_vs_hic.py` (Hi-C
  posterior per contig), `calibrate_with_hic.py` (pbinner P(contaminant) -> Hi-C-foreign rate),
  with R plots and workflow rules.
- ZymoFecal sample in the config (original, pbinner and Hi-C bin sets; Nanomotif left out).

**Findings (ZymoFecal):** CheckM2 can't see most Hi-C-foreign sequence (78% carries no duplicated
single-copy marker); pbinner flags are Hi-C-foreign 36-44% of the time against a base rate of 11%.
**Benchmark effect:** none (no package change).

## 0.6.0 (2026-10-26): calibration leaves the whole contig out

- Calibration scores each pseudo-contig against its bin's profile with *every* chunk of its source
  contig removed, as contig decisions already did. Before, only the chunks the fragment overlapped
  were removed, so the rest of its own contig (a median 33-52% of the profile) stayed in, and
  calibration measured agreement within a contig. Fragments whose contig is its whole bin are skipped.

**Benchmark effect:** ZymoOral and simulated benchmarks identical (mock genomes have no
between-contig variation). ZymoFecal (real gut community, checked against Hi-C, MAPQ >= 20 and strict
calls): the unknown-genome model no longer absorbs everything (share of unbinned contigs from bin-less
genomes 0.995 -> 0.822); inclusions 5 -> 495; of the 380 unbinned contigs Hi-C places confidently, 42
included, all in Hi-C's bin (was 1); flags 460 -> 431, Hi-C precision of flags 31% -> 36%.
human_gut: CheckM2 203 vs 204 high-quality bins, median completeness 95.0 vs 95.1%, contamination 1.00%
(unchanged within noise); run time 25 vs 36 min.

## 0.5.0 (2026-10-23): bin refinement only; Hi-C validation in the workflow

**Breaking.**
- The package does bin refinement only (D22). Removed: plasmid-host assignment (`--plasmids`,
  `--mtases`, `assignments.tsv`, `posteriors.tsv`, `plasmid_param_fit.tsv`), the own-MTase model,
  detectability, and the `simulate`, `evaluate` and `report` subcommands. `pbinner run` is the only
  command.
- Repository layout: `src/pbinner/` (package), `workflow/`, `hic/`, `benchmarks/` (was
  `scripts/`), `dev/` (hooks, prototypes), `docs/`.

**New.**
- `--variation logit`: a logit-normal kernel for how a contig's methylated fraction varies around
  its bin's (default stays `beta`); `calibration/temperature_by_length.tsv` diagnostic.
- `hic/`: Hi-C contacts per contig and bin, a Hi-C bin call per contig, and scoring of each
  method's flags and inclusions against it. The workflow runs it (rules `hic_*`) for samples with
  `hic_r1`/`hic_r2`.

**Benchmark effect:** all 9 scenarios give the same status and bin for every contig as 0.4.0;
metrics equal to 1e-4. One ZymoOral contig (142 kb) changed P(foreign) 0.38 → 0.97 without a
status change (the own-MTase term removed; the methylome-difference gate keeps it in its bin).
The `--variation logit` option gives identical decisions on ZymoOral 2–30 kb; its human_gut test
is pending.

## 0.4.1 (2026-10-23): faster iteration

- Detectability and the redundancy check run threaded.
- `benchmarks/benchmark_suite.py --jobs N` runs scenarios in parallel (timings of such runs are
  marked and not compared with single-job runs).

**Benchmark effect:** results identical (same decisions on all scenarios). The suite takes about a
third of the wall time with `--jobs 3`; the human_gut timing of the threaded steps is reported with
the next human_gut run.

## 0.4.0 (2026-10-23): refinement that holds up on a real gut community

- **Caller model fitted with the bins as labels** (D19). The pooled two-component fit collapsed in
  365 of 367 motif groups on human_gut (a motif methylated in a few bins looks like noise in the
  pool); each group is now fitted with bin membership as labels.
- **A contamination call needs a methylome difference** (D20): besides P(foreign) ≥ 0.5, the
  contig's 95% credible interval for some motif group's methylated fraction must lie at least
  `--min-methylome-difference` (0.3) from its bin's level. New column `methylome_difference`.
- **No inclusion of sequence the bin already holds** (D21): FracMinHash containment of the contig in
  the bin ≥ `--max-redundancy` (0.3) gives status `redundant` instead of `included`. New column
  `redundancy_with_bin`.
- `contig_decisions.tsv` gains `credible_set_95`; `--motif-fit` writes `motif_fit.tsv`.

**Benchmark effect** (vs 0.2.0 code, the last recorded baseline; 3 scenarios each):

| Benchmark | Contaminants found | Flag precision | Put back | Wall time |
|---|---|---|---|---|
| ZymoOral 5–150 kb | 100 → 100% | 96.5 → 100% | 92.6 → 86.2% | 55 → 37 s (−32%) |
| ZymoOral 2–30 kb | 100 → 99.7% | 99.1 → 99.7% | 89.9 → 82.8% | 57 → 37 s (−34%) |
| Simulated look-alikes | 97.0 → 96.4% | 100 → 100% | 0 → 0% | 145 → 122 s (−16%) |

Fewer contigs are put back (the redundancy filter refuses assembly duplicates that the benchmark
truth counts as members). human_gut, CheckM2 (369 bins):

| | Original | 0.3.0 | 0.4.0 |
|---|---|---|---|
| High-quality bins | 198 | 157 | 204 |
| Low-quality bins | 1 | 46 | 3 |
| Median completeness | 93.7% | 92.1% | 95.1% |
| Median contamination | 0.93% | 1.06% | 1.00% |

## 0.3.0 (2026-10-21): refinement workflow with CheckM2

- `workflow/Snakefile`: per sample, runs Nanomotif 1.1.2 (`detect_contamination` +
  `include_contigs`) and pbinner on the same inputs, writes the original and refined bins as FASTA,
  and scores them with CheckM2 1.1.0 (database downloaded by the workflow). Conda environments are
  in `workflow/envs/`; per-sample `methods` chooses which bin sets to compare.
- `workflow/scripts/compare_bins.R`: per-bin and per-method CheckM2 comparison (quality tiers,
  completeness and contamination change per bin, sequence moved), as tables and a figure page.

**Benchmark effect:** none on pbinner (no pbinner code changed). Workflow results (CheckM2):

| Sample | Bins | High-quality: original → Nanomotif / pbinner | Median completeness | Median contamination |
|---|---|---|---|---|
| ZymoOral with planted errors | 10 | 0 → 4 / 9 | 71.4 → 91.8 / 99.8% | 5.7 → 5.7 / 1.7% |
| ZymoOral as binned | 12 | 11 → 11 / 11 | 100 → 100 / 100% | 0.14 → 0.14 / 0.31% |
| human_gut (Nanomotif skipped) | 369 | 198 → – / 157 | 93.7 → – / 92.1% | 0.93 → – / 1.06% |

On human_gut pbinner's refinement makes bins worse: its contamination flags mostly hit genuine
members (see the dev log, D18).

## 0.2.1 (2026-10-21): project framework

- `CLAUDE.md`: project rules (branches only, commit every change, merge with version bump,
  test gate, benchmark and report the effect of every change, dev log outside git).
- Pre-commit hook (`scripts/hooks/`): refuses commits on `main` and failing tests.
- `pbinner --version`.
- `scripts/benchmark_suite.py` with `benchmarks/suite.json`: records accuracy, wall time and peak
  memory per version in the dev log.

**Benchmark effect:** none; no code that changes results. First recorded baseline (0.2.0 code):

| Benchmark | Contaminants found | Flag precision | Put back | Wrongly placed / scenario | Completeness after | Wall time | Peak RAM |
|---|---|---|---|---|---|---|---|
| ZymoOral 5–150 kb | 100% | 96.5% | 92.6% | 1.0 | 98.7% | 55 s | 1.0 GB |
| ZymoOral 2–30 kb | 100% | 99.1% | 89.9% | 0.3 | 98.2% | 57 s | 1.1 GB |
| Simulated look-alikes | 97.0% | 100% | 0% | 0.7 | 76.1% | 145 s | 2.7 GB |

## 0.2.0 (2026-10-21): baseline under version control

Everything before this version was developed without version control; the reasoning is in the dev
log (`sessions/`, `DECISIONS.md`).

**Bin refinement (new focus).**
- Every contig is scored: binned contigs leave-one-out against their own bin, unbinned contigs
  against every bin. `refine.py` turns the posteriors into decisions:
  - contamination: P(foreign) from a mixture whose contamination rate is estimated from the data;
  - inclusion: a contig goes into a bin at posterior ≥ 0.95 (`--include-threshold`); the share of
    unbinned contigs from unbinned genomes is estimated from the data (`--p-unknown` overrides).
- Nanomotif-compatible outputs: `bin_contamination.tsv`, `decontaminated_contig_bin.tsv`,
  `include_contigs.tsv`, `new_contig_bin.tsv`; per-contig decisions in `contig_decisions.tsv`.
- Plasmid-specific parameters (δ, τ_p, own-MTase ρ) apply only to `--plasmids` candidates.
- Unbinned genomes are modelled as a community draw or a relative of a bin (switch probability η,
  weight λ, fitted in calibration with the temperature).
- τ (between-chunk variation) is chosen per motif group.
- Calibration's host-absent test uses only fragments that can tell their bin from its nearest
  competitor.

**Speed and memory (`docs/scalability.md`).**
- Shape-based motif matcher (identical records, 58x faster than regex).
- Parallel streaming pileup pass with a reusable site cache; no in-memory motif records.
- Lookup-table site likelihoods, float32 tables, vectorised NPMLE, summed scores without
  [units × bins × groups] tensors, threaded robust-profile step, fixed calibration budget.
- human_gut (1.73 Gb, 369 bins, 235 GB pileup): about 56 min from scratch, 45 min with the cache,
  against a projected 2 days for 0.1.0.

**Fixes.**
- Caller-model fit could stop at a degenerate optimum depending on row order.
- Motif-group numbering and fragment selection depended on polars group order.
- Fragment sampling assumed sorted input.
- Site-cache paths were relative to the directory the cache was made from.

**Benchmark (vs Nanomotif 1.1.2 include_contigs, same inputs).** ZymoOral, 6 scenarios:
contaminants found 100% (Nanomotif 15–42%), contigs put back 85–97% (46–81%), 0–1 contigs of
unbinned genomes placed in a bin (6–69). Simulated look-alike community: contaminants found
96–98%, almost nothing put back at the 0.95 threshold (methylation cannot separate sibling strains).

## 0.1.0 (2026-10-19)

Plasmid-host assignment from methylation: hierarchical Bayesian model (caller model, discrete
methylation grid, population prior, robust host profiles), pseudo-plasmid calibration,
MTase-aware scoring, assignability, HTML report.
