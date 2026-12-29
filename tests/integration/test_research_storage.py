"""Research storage contracts, using only isolated directories and synthetic data."""
import hashlib
import json
import mmap
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from contextlib import ExitStack

import pytest

from app_layer import ntfs, research_storage as policy
from app_layer.cli import research as cli


@pytest.fixture
def runtime(monkeypatch, tmp_path):
    root = tmp_path / "runtime_layer"
    root.mkdir()
    monkeypatch.setattr(policy, "RUNTIME", root)
    monkeypatch.setattr(policy, "MIN_BYTES", 24)
    monkeypatch.delenv(policy.MODE_ENV, raising=False)
    return root


@pytest.fixture
def reports(runtime):
    path = runtime / "reports" / "study"
    path.mkdir(parents=True)
    return path


@pytest.fixture
def observed(monkeypatch):
    files = []

    class Spy:
        def compress(self, path, info):
            files.append(path)
            return ntfs.Allocation(info.st_size, 5)

    monkeypatch.setattr(ntfs, "for_volume", lambda _: Spy())
    return files


def write(p, data=b"a" * 50):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    return p


def test_changed_work_files_only(runtime, reports, observed):
    prior = write(reports / "prior.csv")
    changed = write(reports / "variant.csv")
    other = write(runtime / "tmp" / "another-run.obj")
    with policy.StudyStorage(reports) as s:
        changed.write_bytes(b"x" * 80)
        x = write(reports / "matrices" / "vol.npy")
        y = write(reports / "tape.bin")
        write(reports / "small.csv", b"123")
        for k in ("report.html", "summary.json", "meta.txt", "data.parquet", "result.zip",
                  "restore.pt", "input.csv", "calendar.csv", "stocks.duckdb", "run.lock", "resume.tmp",
                  "inputs/stock.csv", "raw/market.bin", "models/weights.bin", "checkpoints/step.npy",
                  "feature_parts/tape.npy", "source_snapshots/x.csv", "archives/x.csv"):
            write(reports / k)
        private = s.temporary_file()
        private.write_bytes(b"trial")
        assert not observed and private.exists()
    assert set(observed) == {x, y, changed}
    assert not private.exists() and not private.parent.exists()
    assert prior.exists() and other.exists() and (reports / "resume.tmp").exists()
    assert s.report["removed"] == 1 and s.report["removed_bytes"] == 5
    assert s.report["compressed"] == 3 and s.report["saved_bytes"] == 165
    assert s.finish() == s.report and len(observed) == 3
    log = (runtime / "maintenance" / "research_storage.jsonl").read_text(encoding="utf8")
    assert json.loads(log)["compressed"] == 3
    assert not (reports / "research_storage.jsonl").exists()


@pytest.mark.parametrize("path", [
    "reports", "data", "tdx_data", "models", "runs/agent", "agent_cache/builds/work",
    "reports/feature_dataset_formal_20260713", "reports/FEATURE_DATASET", "reports/research_archives/frozen",
    "reports/work/checkpoints/here", "reports/tmp", "reports/../data", "research/requests", "../external",
])
def test_protected_locations(runtime, observed, path):
    root = runtime / path
    with policy.StudyStorage(root) as s:
        f = write(root / "work.csv")
        assert s.report["state"] == "outside_scope"
        with pytest.raises(RuntimeError):
            s.temporary_file()
    assert not observed and f.exists()


def test_no_blanket_cleanup_and_nonrecursive_owned_files(reports, observed):
    with policy.StudyStorage(reports) as scope:
        d = scope.scratch_directory()
        keep = [write(d / k) for k in ["unknown.csv", "resume.tmp", "latest.pt.tmp", "model.obj",
                                       "saved.bin", "task.json", "subdir/foo.tmp", "tmp123.tmp",
                                       "artifact.obj", "optimizer.tmp", "state.tmp", "weights.tmp"]]
        tmp = scope.temporary_file(".tmp")
        x = scope.compiler_object(reports / "tool.obj")
        x.write_bytes(b"compile")
        with pytest.raises(ValueError):
            scope.temporary_file(".pt")
    assert not x.exists() and not tmp.exists()
    assert scope.report["removed"] == 2
    assert all(p.exists() for p in keep)
    assert not observed


def test_replaced_temp_is_not_owned(reports, observed):
    with policy.StudyStorage(reports) as scope:
        p = scope.temporary_file()
        replacement = write(p.parent / "replace-me")
        replacement.replace(p)
    assert p.read_bytes() == b"a" * 50
    assert scope.report["skipped"] == 1 and scope.report["removed"] == 0


def test_no_cross_job_deletion(reports, observed):
    with policy.StudyStorage(reports) as outer:
        a = outer.temporary_file()
        first = write(reports / "first.npy")
        with policy.StudyStorage(reports / "window") as inner:
            b = inner.temporary_file()
            assert a != b and a.exists() and b.exists()
            second = write(reports / "window" / "second.npy")
        assert a.exists() and not b.exists()
        assert inner.report["issues"][0]["reason"] == "overlapping_studies"
    assert not a.exists() and first.exists() and second.exists()
    assert not observed
    assert outer.report["issues"][0]["reason"] == "overlapping_studies"
    with policy.StudyStorage(reports) as later:
        x = write(reports / "last.csv")
    assert observed == [x] and later.report["compressed"] == 1


@pytest.mark.parametrize("state", ["failed", "partial", "cancelled", "running", "interrupted", "invalid"])
def test_non_completed_root_keeps_disposable_and_checkpoint(state, reports, observed):
    with policy.StudyStorage(reports) as s:
        p = s.temporary_file()
        x = write(reports / "trial.npy")
        content = json.dumps({"status": state}) if state != "invalid" else "{"
        (reports / "status.json").write_text(content)
    assert p.exists() and x.exists() and not observed and s.report["state"] == "incomplete"


@pytest.mark.parametrize("exception", [ValueError, InterruptedError, KeyboardInterrupt, SystemExit])
def test_raised_job_preserves_everything(exception, reports, observed):
    with pytest.raises(exception):
        with policy.StudyStorage(reports) as s:
            tmp = s.temporary_file()
            trial = write(reports / "trial.csv")
            raise exception()
    assert tmp.exists() and trial.exists() and s.report["state"] == "failed" and not observed
    assert not list(policy.RUNTIME.rglob("*.active"))


def test_unsupported_filesystem_does_not_repackage(monkeypatch, reports):
    monkeypatch.setattr(ntfs, "for_volume", lambda _: None)
    with policy.StudyStorage(reports) as s:
        f = write(reports / "readable.npy")
        tmp = s.temporary_file()
    assert f.read_bytes() == b"a" * 50 and not tmp.exists()
    assert list(reports.iterdir()) == [f] and s.report["ntfs"] is False


def test_partial_child_and_engine_contract(reports, observed):
    out = reports / "research_1"
    primary = write(out / "equity.csv")
    write(out / "input.csv")
    write(out / "partial" / "fill.csv")
    write(out / "partial" / "status.json", b'{"status":"partial"}')
    info = {"path": str(out), "run_id": out.name, "status": "completed"}
    assert policy.completed_experiment(info, reports) is None
    write(out / "status.json", b'{"status":"completed"}')
    assert policy.completed_experiment({**info, "reused_run": True}, reports) is None
    assert policy.completed_experiment({**info, "status": "cancelled"}, reports) is None
    assert policy.completed_experiment(info, reports.parent) is None
    assert policy.completed_experiment(info, reports)["compressed"] == 1
    assert observed == [primary]


def test_hardlinks_protect_both_source_and_scratch(reports, observed):
    original = write(reports.parent / "outside.npy")
    with policy.StudyStorage(reports) as s:
        os.link(original, reports / "unsafe.npy")
        temp = s.temporary_file()
        os.link(temp, reports / "alias")
    assert not observed and original.exists() and temp.exists()


def test_linked_directories_and_files_are_out_of_scope(reports, observed):
    out = reports.parent / "backup"
    f = write(out / "preserved.npy")
    link = reports / "link"
    try:
        link.symlink_to(out, target_is_directory=True)
    except OSError:
        if os.name != "nt":
            raise
        # Windows without Developer Mode still permits local junctions.
        import _winapi
        _winapi.CreateJunction(str(out), str(link))
    with policy.StudyStorage(link) as scope:
        assert scope.report["state"] == "outside_scope"
    with policy.StudyStorage(reports):
        write(out / "other.bin")
    assert f.is_file() and not observed


def test_isolated_failure_does_not_replace_result(monkeypatch, reports):
    class Backend:
        def compress(self, path, stamp):
            if path.name == "busy.bin":
                raise PermissionError("file is in use")
            return ntfs.Allocation(50, 1)

    monkeypatch.setattr(ntfs, "for_volume", lambda _: Backend())
    monkeypatch.setattr(policy, "_log", lambda record: (_ for _ in ()).throw(OSError("read only")))
    with policy.StudyStorage(reports) as s:
        locked = write(reports / "busy.bin")
        write(reports / "active.csv")
    assert s.report["compressed"] == 1 and s.report["skipped"] == 2
    assert s.report["state"] == "completed" and locked.exists()


def test_no_changes_for_preview_off_and_list(reports, monkeypatch, observed):
    for i, mode in enumerate(["preview", "off", "unknown"]):
        with policy.StudyStorage(reports, mode=mode) as s:
            write(reports / f"matrix{i}.npy")
        assert s.report["candidates"] == int(mode == "preview")
    monkeypatch.setattr(sys, "argv", ["entry.py", "--list"])
    with policy.study_command(reports) as s:
        assert s.report["state"] == "disabled"
    assert not observed


def test_private_cli_temp_and_environment_restoration(reports, monkeypatch, observed):
    keys = ["TEMP", "TMP", "TMPDIR", "PYTHONDONTWRITEBYTECODE"]
    prior = {name: os.environ.get(name) for name in keys}
    saved = tempfile.tempdir
    monkeypatch.setattr(sys, "argv", ["entry.py"])
    with policy.study_command(reports) as s:
        location = s.temporary_file()
        cmd = "import pathlib,sys; pathlib.Path(sys.argv[1]).write_bytes(b'work')"
        subprocess.run([sys.executable, "-B", "-X", "utf8", "-c", cmd, str(location)], check=True)
        assert location.read_bytes() == b"work"
        assert {name: os.environ.get(name) for name in keys} == prior and saved == tempfile.tempdir
    assert not location.exists() and not location.parent.exists()
    assert {name: os.environ.get(name) for name in keys} == prior and saved == tempfile.tempdir


def test_managed_cli_root_selection():
    assert cli._destination("run", ["--config", "example.json"]).name == "research"
    assert cli._destination("resume", ["--run", "from/old"]) == Path("from")
    assert cli._destination("offline", ["run", "--workspace", "worker"]) == Path("worker")
    assert cli._destination("offline", ["import", "--collection", "archive"]) is None
    assert cli._destination("technical", ["--output=custom"]) == Path("custom")


@pytest.mark.skipif(os.name != "nt", reason="NTFS integration")
def test_live_ntfs_readback_and_mapping(reports):
    if not ntfs.for_volume(reports):
        pytest.skip("No local NTFS compression support")
    original = b"000001,2024-02-14,1.2,1.3,1.4\n" * 45000
    with policy.StudyStorage(reports) as scope:
        f = write(reports / "fills.csv", original)
        stamp = f.stat()
    assert scope.report["compressed"] == 1 and scope.report["saved_bytes"] > 0
    assert f.stat().st_file_attributes & 0x800
    assert f.stat().st_mtime_ns == stamp.st_mtime_ns
    with f.open("rb") as source, mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_READ) as view:
        assert hashlib.sha256(view).digest() == hashlib.sha256(original).digest()
    with policy.StudyStorage(reports) as second:
        pass
    assert second.report["candidates"] == 0


def test_real_job_does_not_invalidate_checkpoints_or_change_training_inputs(runtime, observed):
    import time
    from app_layer.backend.jobs import JobManager
    from app_layer.backend.research_controller import ResearchService

    protected = [
        write(runtime / name) for name in (
            "models/agent/example/latest.pt", "runs/agent/example/checkpoints/resume.pt",
            "agent_cache/builds/formal/cache.npy", "reports/feature_dataset/feature_parts/input.npy",
            "reports/research_archives/archive.zip", "data/source.csv", "tdx_data/input.bin",
        )
    ]
    original = [p.stat().st_mtime_ns for p in protected]
    jobs = JobManager()
    app = ResearchService(jobs, output_root=runtime / "research")
    try:
        job = app.start({"source_type": "demo", "strategy": "sma_trend"})["job_id"]
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and jobs.get_job(job)["status"] in {"queued", "running"}:
            time.sleep(.02)
        rec = app.detail(job)
        assert rec["status"] == "completed"
        assert rec["storage"]["compressed"] == len(observed) > 0
        result_dir = Path(rec["result_path"])
        assert all(p.is_relative_to(result_dir) and p.name != "input.csv" for p in observed)
        assert app.resume({"run": str(result_dir)})["reused_run"] is True
        assert rec["storage"]["compressed"] == len(observed)
        assert original == [p.stat().st_mtime_ns for p in protected]
        assert all(p.read_bytes() == b"a" * 50 for p in protected)
    finally:
        jobs.shutdown()


def test_cli_failure_retains_data_and_success_handles_only_current_attempt(monkeypatch, reports, observed):
    monkeypatch.setattr(sys, "argv", ["research", "run", "--config", "sample.json", "--output", str(reports)])
    artifacts = []

    def job(args):
        assert args[4:6] == ["-m", "research_layer.cli.run"]
        n = len(artifacts)
        path = reports / str(n)
        saved = write(path / "table.csv")
        scratch = write(path / "compile.obj")
        artifacts.append((saved, scratch))
        write(path / "status.json", b'{"status":"completed"}')
        return (2 if n == 0 else 0), {"path": str(path), "status": "completed", "run_id": path.name}

    monkeypatch.setattr(cli, "_execute", job)
    assert cli.main() == 2
    assert not observed
    assert cli.main() == 0
    assert observed == [artifacts[1][0]]
    assert artifacts[0][1].is_file() and artifacts[1][1].is_file()


@pytest.mark.skipif(os.name != "nt", reason="NTFS exclusive file access")
def test_busy_file_is_not_touched(reports):
    if not ntfs.for_volume(reports):
        pytest.skip("No local NTFS compression support")
    f = reports / "busy.bin"
    s = policy.StudyStorage(reports)
    with ExitStack() as handles:
        with s:
            f.write_bytes(b"a" * 800000)
            handle = handles.enter_context(f.open("ab"))
        assert s.report["compressed"] == 0
        assert s.report["skipped"] == 1
        handle.write(b"continued")
    assert f.read_bytes() == b"a" * 800000 + b"continued"
    assert not f.stat().st_file_attributes & 0x800


@pytest.mark.parametrize("mode", ["off", "preview"])
def test_concurrent_off_or_preview_invalidates_outer_snapshot(reports, observed, mode):
    with policy.StudyStorage(reports) as outer:
        with policy.StudyStorage(reports / "other", mode=mode):
            write(reports / "other/new.bin")
    assert not observed and outer.report["issues"][0]["reason"] == "overlapping_studies"
    assert not list(policy.RUNTIME.rglob("*.active"))


@pytest.mark.skipif(os.name != "nt", reason="Windows handle identity")
@pytest.mark.parametrize("replace_directory", [False, True])
def test_windows_path_replacement_between_validation_and_disposition(monkeypatch, reports, replace_directory):
    import _winapi

    original = ntfs.WindowsCompression.discard
    other = policy.RUNTIME.parent / "foreign"
    other.mkdir()

    def redirected(self, path, expected):
        if replace_directory:
            path.parent.rename(path.parent.with_suffix(".kept"))
            _winapi.CreateJunction(str(other), str(path.parent))
        else:
            path.rename(path.with_suffix(".kept"))
        write(path, b"foreign")
        return original(self, path, expected)

    monkeypatch.setattr(ntfs.WindowsCompression, "discard", redirected)
    with policy.StudyStorage(reports) as scope:
        tmp = scope.temporary_file()
        tmp.write_bytes(b"scratch")
    assert tmp.read_bytes() == b"foreign"
    assert not scope.report["removed"] and scope.report["skipped"] > 0
    if replace_directory:
        assert (other/tmp.name).read_bytes() == b"foreign"


@pytest.mark.parametrize("cmd,summary", [
    ("run", {"selected_tasks": 3, "completed_tasks": 2, "failed_tasks": 1}),
    ("run", {"selected_tasks": 3, "completed_tasks": 2, "failed_tasks": 0}),
    ("aggregate", {"status":"incomplete", "failed_tasks":0, "completed_tasks":2, "task_count":4}),
    ("aggregate", {"status":"complete", "failed_tasks":1, "completed_tasks":2, "task_count":3}),
    ("aggregate", {}),
])
def test_offline_zero_exit_with_missing_or_failed_work(monkeypatch, cmd, summary, reports, observed):
    opt = "--workspace" if cmd == "run" else "--collection"
    monkeypatch.setattr(sys, "argv", ["research", "offline", cmd, opt, str(reports)])

    def job(args):
        write(reports/"aggregate.csv")
        return 0, summary

    monkeypatch.setattr(cli, "_execute", job)
    assert cli.main() == 0 and not observed
    log = json.loads((policy.RUNTIME/"maintenance/research_storage.jsonl").read_text(encoding="utf8"))
    assert log["state"] == "incomplete"


def test_shared_runs_parent_cli_resume_only_new_run(monkeypatch, observed, runtime):
    parent = runtime / "research/runs"
    old = parent/"old"
    created = parent/"resumed"
    write(old/"table.csv")
    write(old/"status.json", b'{"status":"cancelled"}')
    monkeypatch.setattr(sys, "argv", ["research", "resume", "--run", str(old)])

    def job(args):
        write(created/"table.csv")
        write(created/"status.json", b'{"status":"completed"}')
        return 0, {"status":"completed", "path":str(created), "run_id":created.name}

    monkeypatch.setattr(cli, "_execute", job)
    assert cli.main()==0 and observed==[created/"table.csv"]


def test_cli_annual_partial_result_skipped(monkeypatch, observed, reports):
    monkeypatch.setattr(sys, "argv", ["research", "annual", "--output", str(reports)])
    write(reports/"a/status.json", b'{"status":"partial"}')
    write(reports/"a/scores.csv")
    monkeypatch.setattr(cli, "_execute", lambda _: (0, {"status":"partial", "path":str(reports/"a"), "run_id":"a"}))
    assert cli.main()==0 and not observed


def test_service_completion_precedes_maintenance_interruption(runtime, monkeypatch):
    from app_layer.backend import research_controller
    from app_layer.backend.jobs import JobManager
    jobs = JobManager()
    app = research_controller.ResearchService(jobs, output_root=runtime/"research")
    monkeypatch.setattr(jobs, "submit", lambda *a: None)
    job = app.start({"source_type":"demo", "strategy":"sma_trend"})["job_id"]
    record = json.loads(app._request_path(job).read_text(encoding="utf-8"))

    def stop(*args):
        raise SystemExit(1)

    monkeypatch.setattr(research_controller,"completed_experiment",stop)
    try:
        with pytest.raises(SystemExit):
            app._run(record)
        fresh = research_controller.ResearchService(jobs, output_root=runtime/"research")
        result = fresh.detail(job)
        assert result["status"] == "completed" and result["result"]["strategy"]
    finally:
        jobs.shutdown()


def test_large_matrix_probe_is_bounded(monkeypatch):
    import random
    from types import SimpleNamespace

    blocks = []
    random_bytes = random.Random(77).randbytes(65536)
    fake = SimpleNamespace(SEEK_SET=os.SEEK_SET,
                           lseek=lambda fd, offset, how: blocks.append(offset),
                           read=lambda fd, length: random_bytes)
    monkeypatch.setattr(ntfs, "os", fake)
    assert ntfs._likely_to_shrink(0, 16 * 1024**2)
    assert not blocks
    assert not ntfs._likely_to_shrink(0, 256 * 1024**2)
    assert len(set(blocks)) == len(blocks) == 20
    fake.read = lambda fd, length: b"0" * length
    assert ntfs._likely_to_shrink(0, 1024**3)


def test_low_gain_is_not_counted_as_compressed_or_failed(monkeypatch, reports):
    class Backend:
        def compress(self, path, stamp):
            return None

    monkeypatch.setattr(ntfs, "for_volume", lambda _: Backend())
    with policy.StudyStorage(reports) as s:
        p = write(reports / "ranks.npy")
    assert s.report["low_gain"] == 1
    assert s.report["compressed"] == s.report["skipped"] == s.report["saved_bytes"] == 0
    assert p.read_bytes() == b"a" * 50


def test_delegated_replay_keeps_single_owner(monkeypatch, reports, observed):
    monkeypatch.setattr(sys, "argv", ["run.py"])
    with policy.study_command(reports) as parent:
        with monkeypatch.context() as child_env:
            child_env.setenv(policy.MODE_ENV, "managed_by_parent")
            with policy.study_command(reports) as child:
                assert child.report["state"] == "disabled"
                data = write(reports / "year.csv")
    assert parent.report["compressed"] == 1 and observed == [data]
