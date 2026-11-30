"""The site cache: rebuilt when the motif table or the pileup changes, and never reused with part files
that another, interrupted run left under an old manifest."""
import contextlib
import io
import json
import os
import shutil

import pytest

import synth
from helpers import DECISION_FILES, Run, assert_same_outputs, copy_cache, logged, run_pipeline


class _Stop(Exception):
    """Raised by the patched pipeline to end a run early."""


def _until_cache(monkeypatch, **kw) -> Run:
    """Run the pipeline only up to the site cache (pass 1 or its reuse, and the manifest), then stop: the
    first step after the cache raises. Enough to see whether the cache was reused or rebuilt, in a
    fraction of a full run."""
    from epirefine import pipeline

    def stop(*a, **k):
        raise _Stop
    buf = io.StringIO()
    with monkeypatch.context() as mp:
        mp.setattr(pipeline, "noisy_groups", stop)
        with pytest.raises(_Stop), contextlib.redirect_stdout(buf):
            pipeline.run(workers=1, **kw)
    return Run(kw["out"], buf.getvalue())


def _private_copy(community, directory) -> synth.Community:
    """The community's input files copied to a directory the test may change."""
    import dataclasses
    directory.mkdir()
    paths = {}
    for name in ("assembly", "pileup", "contig_bin", "motifs"):
        paths[name] = directory / getattr(community, name).name
        shutil.copy(getattr(community, name), paths[name])
    return dataclasses.replace(community, directory=directory, **paths)


def _manifest(out) -> dict:
    return json.loads((out / "cache" / "manifest.json").read_text())


def test_changed_motif_table_rebuilds_the_cache(community, base_run, tmp_path, monkeypatch):
    more = tmp_path / "bin-motifs.tsv"
    more.write_text(community.motifs.read_text() + "binA\tm\tGGCC\t2\t900\t100\tpalindrome\tNA\tNA\tNA\tNA\n")
    out = copy_cache(base_run, tmp_path / "out")
    before = _manifest(out)
    run = _until_cache(monkeypatch, **{**community.args(out), "motifs_path": str(more)})
    assert run.ran_pileup_pass and not run.reused_cache
    after = _manifest(out)
    assert after["inputs"]["motifs"] == before["inputs"]["motifs"] + ["GGCC_m-2"]
    assert after["inputs"]["pileup"] == before["inputs"]["pileup"]


def test_unchanged_inputs_reuse_the_cache_wherever_it_lies(community, base_run, tmp_path, monkeypatch):
    """Same inputs, the cache copied to another directory and passed with --cache-dir: reused."""
    cache = tmp_path / "elsewhere"
    shutil.copytree(base_run.out / "cache", cache)
    run = _until_cache(monkeypatch, **community.args(tmp_path / "out", cache_dir=str(cache)))
    assert run.reused_cache and not run.ran_pileup_pass
    assert not (tmp_path / "out" / "cache").exists()


def test_changed_pileup_rebuilds_the_cache(community, tmp_path, monkeypatch):
    """Rows of one contig removed from the pileup (size changes): the next run re-reads the pileup and that
    contig has no sites."""
    com = _private_copy(community, tmp_path / "in")
    out = tmp_path / "out"
    first = _until_cache(monkeypatch, **com.args(out))
    assert first.ran_pileup_pass
    again = _until_cache(monkeypatch, **com.args(out))
    assert again.reused_cache
    gone = community.orphans[0]
    rows = [r for r in com.pileup.read_text().splitlines(keepends=True) if not r.startswith(gone + "\t")]
    com.pileup.write_text("".join(rows))
    run = run_pipeline(**com.args(out, do_calibrate=False))
    assert run.ran_pileup_pass and not run.reused_cache
    row = run.decisions[gone]
    assert row["n_sites"] == 0 and row["status"] == "low_coverage"


def test_changed_pileup_of_same_size_and_mtime_rebuilds_the_cache(community, tmp_path, monkeypatch):
    """The content fingerprint (format 2) notices a pileup replaced by one of the same size and modification time
    (review 08, section 3.2; a strict expected failure until 0.12)."""
    com = _private_copy(community, tmp_path / "in")
    out = tmp_path / "out"
    _until_cache(monkeypatch, **com.args(out))
    st = com.pileup.stat()
    target = next(iter(community.missing))
    data = com.pileup.read_bytes()
    changed = b"".join(r.replace(b"\t+\t", b"\t-\t") if r.startswith(target.encode() + b"\t") else r
                       for r in data.splitlines(keepends=True))
    assert changed != data and len(changed) == len(data)
    com.pileup.write_bytes(changed)
    os.utime(com.pileup, ns=(st.st_atime_ns, st.st_mtime_ns))
    run = _until_cache(monkeypatch, **com.args(out))
    assert run.ran_pileup_pass and not run.reused_cache


def _interrupted_rebuild(community, out, monkeypatch, tmp_path, after_parts: bool):
    """A second run on the same cache with another motif table (the first motif row dropped: one group fewer,
    the others renumbered), killed during the pileup pass (no part written yet) or just after it (all parts
    written, manifest not yet)."""
    from epirefine import pipeline
    header, _, *rows = community.motifs.read_text().splitlines(keepends=True)
    fewer = tmp_path / "fewer-motifs.tsv"
    fewer.write_text(header + "".join(rows))
    real = pipeline.extract_sites

    def killed(*a, **kw):
        if after_parts:
            real(*a, **kw)
        raise _Stop
    with monkeypatch.context() as mp:
        mp.setattr(pipeline, "extract_sites", killed)
        with pytest.raises(_Stop):
            logged(pipeline.run, **{**community.args(out, workers=1), "motifs_path": str(fewer)})


def _rerun_is_safe(community, base_run, out):
    """Repeating the first run's command on that cache must rebuild the cache or stop with an error; if it
    completes, its decisions must be those of the first run."""
    try:
        rerun = run_pipeline(**community.args(out))
    except Exception:
        return  # loud: the user sees that the cache is unusable
    assert_same_outputs(base_run.out, rerun.out, DECISION_FILES)
    assert not rerun.reused_cache, "the cache of an interrupted rebuild was reused"


def test_interrupted_rebuild_is_not_reused(community, base_run, tmp_path, monkeypatch):
    """A rebuild for other motifs killed between the pileup pass and the manifest: the manifest is deleted before
    a rebuild starts, so the first command rebuilds instead of reusing the other run's part files (review 01
    finding 2, review 08 F7; a strict xfail until 0.11)."""
    out = copy_cache(base_run, tmp_path / "out")
    _interrupted_rebuild(community, out, monkeypatch, tmp_path, after_parts=True)
    _rerun_is_safe(community, base_run, out)


def test_rebuild_killed_during_the_pileup_pass_is_not_reused(community, base_run, tmp_path, monkeypatch):
    """Killed before any part was rewritten: the old parts are gone, so the stale manifest cannot be used
    silently (today the rerun stops with a missing-file error; rebuilding would be fine too)."""
    out = copy_cache(base_run, tmp_path / "out")
    _interrupted_rebuild(community, out, monkeypatch, tmp_path, after_parts=False)
    assert not list((out / "cache" / "sites").glob("*.parquet"))
    _rerun_is_safe(community, base_run, out)


def test_pairing_rule_that_pairs_the_same_motifs_shares_the_cache(community, base_run, tmp_path):
    """--complement-pairs position and sequence (the default) pair this motif list identically: the sites
    are the same, so the cache of one serves the other and the decisions do not change."""
    out = copy_cache(base_run, tmp_path / "out")
    run = run_pipeline(**community.args(out), complement_pairs="position")
    assert run.reused_cache
    assert_same_outputs(base_run.out, run.out, DECISION_FILES)


# ---------------------------------------------------------------------------------------------------------
# format, fingerprint, old caches, lock and the check without a run

def _as_format_1(cache):
    """The manifest as 0.11 wrote it: inputs and parts only."""
    man = json.loads((cache / "manifest.json").read_text())
    (cache / "manifest.json").write_text(json.dumps({"inputs": man["inputs"], "parts": man["parts"]}))


def test_new_manifest_has_format_and_fingerprints(base_run):
    from epirefine import sitecache
    man = _manifest(base_run.out)
    assert man["format"] == sitecache.FORMAT == 2
    assert set(man["fingerprints"]) == {"assembly", "pileup"}
    assert man["fingerprints"]["pileup"]["blocks"] == "all"  # a small file is hashed whole


def test_format_1_cache_is_reused_and_upgraded_without_a_pileup_pass(community, base_run, tmp_path, monkeypatch):
    """A cache written by 0.11 (no format, no fingerprints) is reused as it is; the upgrade adds the fingerprints
    and the upgraded cache is reused too. The same decisions throughout."""
    from epirefine import sitecache
    out = copy_cache(base_run, tmp_path / "out")
    _as_format_1(out / "cache")
    run = run_pipeline(**community.args(out))
    assert run.reused_cache and not run.ran_pileup_pass and "format 1" in run.log
    assert "format" not in _manifest(out)  # a run does not write into a cache it reuses
    assert_same_outputs(base_run.out, run.out, DECISION_FILES)
    paths = {"assembly": str(community.assembly), "pileup": str(community.pileup)}
    assert sitecache.upgrade(out / "cache", paths) == "upgraded to format 2"
    assert _manifest(out)["fingerprints"] == _manifest(base_run.out)["fingerprints"]
    assert sitecache.upgrade(out / "cache", paths) == "already format 2"
    again = _until_cache(monkeypatch, **community.args(out))
    assert again.reused_cache and "key and fingerprints match" in again.log


def test_upgrade_refuses_other_inputs(community, base_run, tmp_path):
    from epirefine import sitecache
    out = copy_cache(base_run, tmp_path / "out")
    _as_format_1(out / "cache")
    com = _private_copy(community, tmp_path / "in")
    msg = sitecache.upgrade(out / "cache", {"assembly": str(com.assembly), "pileup": str(com.pileup)})
    assert msg.startswith("not upgraded") and "format" not in _manifest(out)


def test_newer_format_is_not_overwritten(community, base_run, tmp_path):
    from epirefine.io import InputError
    out = copy_cache(base_run, tmp_path / "out")
    man = _manifest(out)
    man["format"] = 99
    (out / "cache" / "manifest.json").write_text(json.dumps(man))
    with pytest.raises(InputError, match="newer epirefine"):
        run_pipeline(**community.args(out))


def test_missing_part_file_rebuilds_the_cache(community, base_run, tmp_path, monkeypatch):
    out = copy_cache(base_run, tmp_path / "out")
    next((out / "cache" / "sites").glob("*.parquet")).unlink()
    run = _until_cache(monkeypatch, **community.args(out))
    assert run.ran_pileup_pass and "part files missing" in run.log


def test_check_cache_says_reused_or_rebuild(community, base_run, tmp_path):
    from epirefine.pipeline import check_cache
    out = copy_cache(base_run, tmp_path / "out")
    args = dict(assembly=str(community.assembly), pileup=str(community.pileup), motifs_path=str(community.motifs))
    assert check_cache(out / "cache", **args)[0]
    _as_format_1(out / "cache")
    ok, why = check_cache(out / "cache", **args)
    assert ok and "format 1" in why
    more = tmp_path / "bin-motifs.tsv"
    more.write_text(community.motifs.read_text() + "binA\tm\tGGCC\t2\t900\t100\tpalindrome\tNA\tNA\tNA\tNA\n")
    ok, why = check_cache(out / "cache", **{**args, "motifs_path": str(more)})
    assert not ok and "motifs" in why
    assert not check_cache(tmp_path / "nothing", **args)[0]


def test_cli_cache_check(community, base_run, tmp_path, capsys):
    from epirefine.cli import main
    out = copy_cache(base_run, tmp_path / "out")
    main(["cache", "check", "--cache-dir", str(out / "cache"), "--assembly", str(community.assembly),
          "--pileup", str(community.pileup), "--motifs", str(community.motifs)])
    assert capsys.readouterr().out.startswith("reused")


def test_lock_shared_readers_exclusive_writer(tmp_path):
    """Readers share the lock; a writer cannot take it while a reader holds it, and readers wait for a writer."""
    from epirefine.sitecache import CacheLock
    a, b, w = CacheLock(tmp_path), CacheLock(tmp_path), CacheLock(tmp_path)
    a.shared(); b.shared()
    assert not w.try_exclusive()
    a.release()
    assert not w.try_exclusive()
    b.release()
    assert w.try_exclusive()
    r = CacheLock(tmp_path)
    import fcntl
    with pytest.raises(BlockingIOError):
        r._open(); fcntl.flock(r.fh, fcntl.LOCK_SH | fcntl.LOCK_NB)
    w.release(); r.release()


def test_run_releases_its_lock(community, base_run, tmp_path, monkeypatch):
    """After a run, finished or stopped, nothing holds the cache's lock."""
    from epirefine.sitecache import CacheLock
    out = copy_cache(base_run, tmp_path / "out")
    _until_cache(monkeypatch, **community.args(out))
    w = CacheLock(out / "cache")
    assert w.try_exclusive()
    w.release()


def test_rebuild_waits_for_a_reader(community, base_run, tmp_path):
    """A run that must rebuild a cache another run reads waits for it (here: gives up waiting = blocks)."""
    import threading
    from epirefine.sitecache import CacheLock
    out = copy_cache(base_run, tmp_path / "out")
    reader = CacheLock(out / "cache")
    reader.shared()
    more = tmp_path / "bin-motifs.tsv"
    more.write_text(community.motifs.read_text() + "binA\tm\tGGCC\t2\t900\t100\tpalindrome\tNA\tNA\tNA\tNA\n")
    done = threading.Event()

    def other():
        run_pipeline(**{**community.args(out, do_calibrate=False), "motifs_path": str(more)})
        done.set()
    t = threading.Thread(target=other, daemon=True)
    t.start()
    assert not done.wait(3)  # blocked on the reader's lock
    assert "GGCC_m-2" not in json.dumps(_manifest(out))
    reader.release()
    t.join(120)
    assert done.is_set() and "GGCC_m-2" in json.dumps(_manifest(out))


def test_cache_of_strand_sites_sum_is_not_reused_by_the_default(community, base_run, sum_run, tmp_path, capsys):
    """A cache built with --strand-sites sum (every cache of 0.12.0 and earlier) is not reused by a run at the default
    --strand-sites groups: the key names the rule, and the reason says that --strand-sites sum would reuse it. A
    groups cache is not reused by sum either."""
    from epirefine.cli import main
    from epirefine.pipeline import check_cache
    args = dict(assembly=str(community.assembly), pileup=str(community.pileup), motifs_path=str(community.motifs))
    old = copy_cache(sum_run, tmp_path / "old") / "cache"
    assert "strand_sites" not in json.loads((old / "manifest.json").read_text())["inputs"]  # as 0.12.0 wrote it
    ok, why = check_cache(old, **args)
    assert not ok and "inputs differ (strand_sites)" in why and "give --strand-sites sum to reuse it" in why
    assert check_cache(old, **args, strand_sites="sum")[0]
    new = copy_cache(base_run, tmp_path / "new") / "cache"
    assert json.loads((new / "manifest.json").read_text())["inputs"]["strand_sites"] == "groups+half"
    ok, why = check_cache(new, **args, strand_sites="sum")
    assert not ok and "strand_sites" in why and "to reuse it" not in why
    with pytest.raises(SystemExit):
        main(["cache", "check", "--cache-dir", str(old), "--assembly", str(community.assembly),
              "--pileup", str(community.pileup), "--motifs", str(community.motifs)])
    assert capsys.readouterr().out.startswith("would rebuild: inputs differ (strand_sites)")


def test_cli_default_is_strand_sites_groups():
    from epirefine.cli import build_parser
    a = build_parser().parse_args(["run", "--assembly", "a", "--pileup", "p", "--contig-bin", "c", "--motifs", "m",
                                   "--out", "o"])
    assert a.strand_sites == "groups"


def test_rerun_of_a_run_without_a_strand_rule_uses_sum(base_run, tmp_path):
    """A params.json from before 0.11.1 has no strand_sites: its sites were those of --strand-sites sum, which a rerun
    keeps; a recorded rule is repeated as recorded."""
    from epirefine.runinfo import rerun_arguments
    par = json.loads((base_run.out / "params.json").read_text())
    assert par["strand_sites"] == "groups"
    assert rerun_arguments(par, tmp_path / "again", log=lambda m: None)["strand_sites"] == "groups"
    par.pop("strand_sites")
    assert rerun_arguments(par, tmp_path / "again", log=lambda m: None)["strand_sites"] == "sum"
