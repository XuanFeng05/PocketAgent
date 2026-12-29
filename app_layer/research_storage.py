"""End-of-study storage policy. Never infer that a pre-existing file is disposable."""
from __future__ import annotations

import json
import logging
import os
import sys
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
import stat
import tempfile
from datetime import datetime, timezone
from uuid import uuid4

from app_layer import ntfs


RUNTIME = Path(__file__).resolve().parents[1] / "runtime_layer"
MIN_BYTES = 512 * 1024
MODE_ENV = "POCKETAGENT_RESEARCH_STORAGE"
logger = logging.getLogger(__name__)

# Only tables and numerical work files. Exclude input snapshots, checkpoints,
# metadata, packaged results, executable programs and already encoded formats.
_EXTENSIONS = {".csv", ".npy", ".bin"}
_RESERVED = {
    "data", "data_us", "tdx_data", "raw", "input", "inputs", "source", "sources",
    "snapshot", "snapshots", "source_snapshots", "market_parts", "cache_parts",
    "feature_parts", "agent_cache", "agent", "features", "training", "models",
    "checkpoints", "checkpoint", "recovery", "archive", "archives", "research_archives",
    "backup", "backups", "bundles", "requests", "locks", "tmp", "scratch", "logs",
}
_SNAPSHOT_NAMES = {"input.csv", "calendar.csv", "symbols.csv", "universe.csv"}
# Reparse point, offline, sparse, read-only or encrypted. Never trigger hydration.
_UNSAFE = 0x400 | 0x1000 | 0x200 | 0x1 | 0x4000
_COMPRESSED = 0x800


def _reserved(name: str) -> bool:
    name = name.casefold()
    return name.startswith((".", "feature_dataset", "checkpoint_", "backup_", "research_archive")) or name in _RESERVED


def _directory(path: Path, *, create: bool = False) -> bool:
    """Check each component from the repository down, before any creation."""
    if not path.is_absolute() or not path.is_relative_to(RUNTIME):
        return False
    current = RUNTIME.parent
    for part in path.relative_to(RUNTIME.parent).parts:
        if part in {".", ".."} or ":" in part:
            return False
        current = current / part
        try:
            info = current.lstat()
        except FileNotFoundError:
            if not create:
                continue
            current.mkdir(exist_ok=True)
            info = current.lstat()
        if not stat.S_ISDIR(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
            return False
    return path.resolve(strict=False) == path


def _report_path(directory: Path) -> bool:
    if not directory.is_relative_to(RUNTIME):
        return False
    parts = directory.relative_to(RUNTIME).parts
    if parts[:2] == ("research", "runs"):
        parts = parts[2:]
    elif parts[:1] == ("reports",):
        parts = parts[1:]
    else:
        return False
    return bool(parts) and not any(_reserved(x) for x in parts) and _directory(directory)


def _regular(info: os.stat_result) -> bool:
    return (stat.S_ISREG(info.st_mode) and info.st_nlink == 1
            and not (getattr(info, "st_file_attributes", 0) & _UNSAFE))


def _version(info: os.stat_result):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


def _finished(directory: Path, *, require_status: bool = False) -> bool:
    status = directory / "status.json"
    try:
        info = status.lstat()
    except FileNotFoundError:
        return not require_status
    if not _regular(info) or info.st_size > 256 * 1024:
        return False
    try:
        record = json.loads(status.read_text(encoding="utf-8-sig"))
        return isinstance(record, dict) and record.get("status") == "completed"
    except (OSError, ValueError):
        return False


def _outputs(directory: Path, *, completed_only: bool = False):
    """Do not follow links, junctions, protected subtrees or arbitrary paths."""
    if not _report_path(directory) or not directory.is_dir():
        return
    stack = [directory]
    while stack:
        parent = stack.pop()
        if not _directory(parent) or (completed_only and not _finished(parent)):
            continue
        with os.scandir(parent) as stream:
            for entry in stream:
                if _reserved(entry.name):
                    continue
                path = Path(entry.path)
                if entry.is_dir(follow_symlinks=False):
                    if not (getattr(entry.stat(follow_symlinks=False), "st_file_attributes", 0) & 0x400):
                        stack.append(path)
                    continue
                if (path.suffix.lower() not in _EXTENSIONS or path.name.casefold() in _SNAPSHOT_NAMES
                        or path.name.casefold().startswith(("input_", "checkpoint.", "snapshot_"))):
                    continue
                info = entry.stat(follow_symlinks=False)
                if info.st_size < MIN_BYTES or getattr(info, "st_file_attributes", 0) & (_UNSAFE | _COMPRESSED):
                    continue
                # Windows directory enumeration omits the file ID and hard-link count.
                info = path.lstat()
                if _regular(info):
                    yield path, info


def _log(record: dict) -> None:
    # The log lives outside every signed result directory and contains no market data.
    directory = RUNTIME / "maintenance"
    if not _directory(directory, create=True):
        return
    target = directory / "research_storage.jsonl"
    try:
        if not _regular(target.lstat()):
            return
    except FileNotFoundError:
        pass
    flags = os.O_APPEND | os.O_CREAT | os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
    fd = os.open(target, flags, 0o600)
    try:
        current = os.fstat(fd)
        if (_regular(current) and _directory(directory) and _regular(target.lstat())
                and os.path.samestat(current, target.lstat())):
            os.write(fd, (json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n").encode())
    finally:
        os.close(fd)


class _Activity:
    """Overlapping writers invalidate the delta for a shared study tree.

    Signals do not block the jobs. The directory timestamp also detects a
    second study that starts and finishes before the first one finishes.
    """

    def __init__(self, report: Path):
        parts = report.relative_to(RUNTIME).parts
        key = "/".join(parts[:2]).casefold().encode()
        self.root = RUNTIME / "maintenance" / "active" / sha256(key).hexdigest()[:20]
        if not _directory(self.root, create=True):
            raise ValueError("Unsafe storage activity directory")
        self.marker = tempfile.NamedTemporaryFile(dir=self.root, prefix=f"{os.getpid()}-", suffix=".active")
        try:
            self.started = self.root.stat().st_mtime_ns
            self.shared = False
            for path in self.root.glob("*.active"):
                if path != Path(self.marker.name):
                    import psutil
                    pid = path.name.partition("-")[0]
                    if not pid.isdigit() or psutil.pid_exists(int(pid)):
                        self.shared = True
                        break
        except BaseException:
            self.marker.close()
            raise

    def changed(self):
        return self.shared or self.root.lstat().st_mtime_ns != self.started


class StudyStorage:
    """Manage only one known report tree and temporary files allocated here.

    The context manager snapshots existing work files before the run. Nothing
    is compressed or removed on an exception or an explicitly incomplete run.
    """

    def __init__(self, output: str | Path, *, mode: str | None = None):
        self.output = Path(output).absolute()
        selected = os.getenv(MODE_ENV, "auto") if mode is None else mode
        self.mode = selected if selected in {"auto", "preview"} else "off"
        self.id = uuid4().hex
        self._before: dict[Path, tuple] = {}
        self._owned: dict[Path, tuple] = {}
        self._scratch: Path | None = None
        self._scratch_id: tuple | None = None
        self._activity: _Activity | None = None
        self._started = False
        self._done = False
        self._state = "completed"
        self.report = dict(id=self.id, mode=self.mode, state="pending", candidates=0,
                           compressed=0, saved_bytes=0, low_gain=0, removed=0, removed_bytes=0, skipped=0, issues=[])

    def _issue(self, reason, path=None):
        self.report["skipped"] += 1
        if len(self.report["issues"]) < 8:
            item = {"reason": reason if isinstance(reason, str) else type(reason).__name__}
            if path is not None:
                item["file"] = path.name[:128]
            self.report["issues"].append(item)

    def __enter__(self):
        self._start(fresh=False)
        return self

    def _start(self, *, fresh: bool):
        if self._started or self._done:
            raise RuntimeError("A study storage scope can only run once")
        self._started = True
        try:
            if not _report_path(self.output):
                self.report["state"] = "outside_scope"
                return
            self.report["output"] = self.output.relative_to(RUNTIME).as_posix()
            if not fresh:
                # Preview and off jobs also write results. Let another active
                # job know that it cannot own the whole directory's changes.
                self._activity = _Activity(self.output)
            if self.mode == "off":
                self.report["state"] = "disabled"
                return
            if not fresh:
                self._before = {p: _version(info) for p, info in _outputs(self.output)}
            self.report["state"] = "running"
        except Exception as exc:
            # Do not convert a failed inventory into permission to process old files.
            self._issue(exc)
            self.report["state"] = "inventory_failed"
            self._release()

    def _release(self):
        if self._activity is not None:
            try:
                self._activity.marker.close()
            except OSError as exc:
                self._issue(exc)
            self._activity = None

    def scratch_directory(self) -> Path:
        """Private, non-shared staging area. Never reuse a directory from another job."""
        if self._done or self.report["state"] != "running":
            raise RuntimeError("No active storage scope")
        if self._scratch is None:
            parent = RUNTIME / "tmp" / "research"
            if not _directory(parent, create=True):
                raise ValueError("Unsafe research temporary directory")
            directory = Path(tempfile.mkdtemp(prefix=self.id + "-", dir=parent))
            info = directory.lstat()
            self._scratch_id = info.st_dev, info.st_ino
            self._scratch = directory
        if not self._same_scratch():
            raise ValueError("Research temporary directory has changed")
        return self._scratch

    def _same_scratch(self) -> bool:
        if self._scratch is None or not _directory(self._scratch):
            return False
        info = self._scratch.lstat()
        return bool(info.st_ino and (info.st_dev, info.st_ino) == self._scratch_id)

    def temporary_file(self, suffix: str = ".tmp") -> Path:
        """Reserve a brand new disposable file. No registration of existing paths."""
        if suffix not in {".obj", ".tmp", ".scratch"}:
            raise ValueError("Only explicit scratch files are supported")
        fd, name = tempfile.mkstemp(prefix="pa-", suffix=suffix, dir=self.scratch_directory())
        try:
            info = os.fstat(fd)
            self._owned[Path(name)] = (info.st_dev, info.st_ino)
        finally:
            os.close(fd)
        return Path(name)

    def compiler_object(self, legacy: Path) -> Path:
        """Leave the reusable executable in its original location."""
        if self.report["state"] == "running" and not self._done and self.mode == "auto":
            try:
                return self.temporary_file(".obj")
            except Exception as exc:
                self._issue(exc)
        return legacy

    def incomplete(self) -> None:
        self._state = "incomplete"

    def _clean(self):
        if self._scratch is None:
            return
        if not self._same_scratch():
            self._issue("temporary_root_replaced")
            return
        # Even inside our private directory a suffix is not proof of ownership.
        for path, identity in self._owned.items():
            try:
                info = path.lstat()
                if (not self._same_scratch() or path.parent != self._scratch
                        or not _regular(info) or not identity[1] or identity != (info.st_dev, info.st_ino)):
                    self._issue("temporary_replaced", path)
                    continue
                if self.mode == "auto":
                    if os.name == "nt":
                        ntfs.WindowsCompression(path.parent).discard(path, info)
                    else:
                        self._discard_posix(path, info)
                    self.report["removed"] += 1
                    self.report["removed_bytes"] += info.st_size
            except FileNotFoundError:
                pass
            except OSError as exc:
                self._issue(exc, path)
        if self.mode == "auto" and self._same_scratch():
            if not any(self._scratch.iterdir()):
                self._scratch.rmdir()
            else:
                self.report["retained_scratch"] = self._scratch.name

    def _discard_posix(self, path, expected):
        # Anchor operations to the private directory even if it is renamed.
        fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            parent = os.fstat(fd)
            item = os.stat(path.name, dir_fd=fd, follow_symlinks=False)
            if ((parent.st_dev, parent.st_ino) != self._scratch_id
                    or not _regular(item) or _version(item) != _version(expected)):
                raise OSError("Temporary identity changed")
            os.unlink(path.name, dir_fd=fd)
        finally:
            os.close(fd)

    def _compress(self):
        compressor = None
        for path, info in _outputs(self.output, completed_only=True):
            if self._before.get(path) == _version(info):
                continue
            self.report["candidates"] += 1
            if self.mode == "preview":
                continue
            if self._activity is not None and self._activity.changed():
                self._issue("overlapping_studies")
                break
            if compressor is None:
                compressor = ntfs.for_volume(self.output)
                self.report["ntfs"] = compressor is not None
                if compressor is None:
                    self._issue("unsupported_volume")
                    break
            try:
                if not _directory(path.parent):
                    self._issue("redirected", path)
                    continue
                allocation = compressor.compress(path, info)
                if allocation is None:
                    self.report["low_gain"] += 1
                    continue
                self.report["compressed"] += 1
                self.report["saved_bytes"] += allocation.before - allocation.after
            except Exception as exc:
                self._issue(exc, path)

    def __exit__(self, exc_type, exc, traceback):
        self.finish("failed" if exc_type is not None else self._state)
        return False

    def finish(self, state="completed") -> dict:
        if self._done or not self._started:
            return self.report
        self._done = True
        if self.report["state"] != "running":
            self._release()
            return self.report
        self.report["state"] = state
        self.report["temporary_files"] = len(self._owned)
        try:
            if state == "completed":
                if not _report_path(self.output) or not _finished(self.output):
                    self.report["state"] = "incomplete"
                else:
                    self._clean()
                    self._compress()
        except Exception as exc:
            self._issue(exc)
        finally:
            self._release()
        self.report["finished_at"] = datetime.now(timezone.utc).isoformat()
        try:
            _log(self.report)
        except Exception as exc:
            self._issue(exc)
        if self.report["skipped"] and self.report.get("ntfs") is not False:
            logger.warning("Research storage skipped %s item(s) for %s", self.report["skipped"], self.id)
        return self.report


def offline_complete(action: str, result: dict) -> bool:
    """Offline JSON can report failed or incomplete work with exit code zero."""
    if result.get("failed_tasks") != 0:
        return False
    count = result.get("completed_tasks")
    if type(count) is not int or count < 0:
        return False
    if action == "run":
        return count == result.get("selected_tasks")
    return (action == "aggregate" and result.get("status") == "complete"
            and not result.get("missing_task_ids") and count == result.get("task_count"))


def completed_experiment(result: dict, parent: Path) -> dict | None:
    """Only for a newly allocated, unique run already committed by the engine."""
    try:
        if (result.get("status") != "completed" or result.get("reused_run")
                or result.get("failed_tasks") or result.get("failed")):
            return None
        output = Path(result["path"]).absolute()
        if (output.parent != Path(parent).absolute() or output.name != result["run_id"]
                or not _report_path(output) or not _finished(output, require_status=True)):
            return None
        storage = StudyStorage(output)
        storage._start(fresh=True)
        return storage.finish()
    except Exception as exc:
        # A best-effort storage failure cannot turn a committed run into a failed job.
        logger.warning("Research storage unavailable: %s", type(exc).__name__)
        return None


@contextmanager
def study_command(output: str | Path):
    """Run a study without changing other workers' environment or temporary paths."""
    listing = any(x in sys.argv[1:] for x in ("--list", "--help", "-h"))
    if listing or os.getenv(MODE_ENV) == "managed_by_parent":
        scope = StudyStorage(output, mode="off")
        scope.report["state"] = "disabled"
        yield scope
        return
    with StudyStorage(output) as storage:
        yield storage
    print_summary(storage.report)


def print_summary(report: dict | None) -> None:
    """Keep the engine's stdout JSON valid even when writing a storage receipt."""
    if not report or not (report["candidates"] or report.get("temporary_files") or report.get("skipped")):
        return
    try:
        print(f"[storage] {report['mode']} candidates={report['candidates']} compressed={report['compressed']} "
              f"saved={report['saved_bytes']}B low_gain={report['low_gain']} "
              f"removed={report['removed']} skipped={report['skipped']}", file=sys.stderr)
    except (OSError, ValueError):
        pass
