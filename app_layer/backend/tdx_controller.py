"""Local directory selection, discovery, preview and background TDX import."""
from __future__ import annotations

from collections import Counter, OrderedDict
from contextlib import contextmanager
import csv
import hashlib
import json
import os
import re
from pathlib import Path
import subprocess
import sys
from threading import Lock
from uuid import uuid4

import pandas as pd

from app_layer.backend.data_controller import normalize_symbol_list, resolve_project_path
from app_layer.backend.jobs import JobManager
from data_layer.storage.partitioned_storage import save_kline_to_market_shard
from data_layer.tdx_inventory import KINDS, TdxInventory, UnscaledPrice, source_root
from data_layer.tdx_local import BAR_FORMATS, CACHE_KINDS

DESTINATION = Path(__file__).resolve().parents[2] / "runtime_layer/tdx_data"
START_LOCK = Lock()


def choose_source(initial):
    """Run the native modal dialog in its own GUI thread/process, only on user click."""
    script = """
import json, sys, tkinter as tk
from tkinter import filedialog
root = tk.Tk()
root.withdraw()
try:
    root.attributes('-topmost', True)
    folder = filedialog.askdirectory(parent=root, title='选择招商证券安装目录或 vipdoc', initialdir=sys.argv[1], mustexist=True)
    print(json.dumps(folder or ''))
finally:
    root.destroy()
"""
    hint = Path(initial or Path.home())
    if not hint.is_dir():
        hint = Path.home()
    result = subprocess.run([sys.executable, "-c", script, str(hint)], capture_output=True,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if result.returncode:
        raise ValueError("无法打开本机目录选择器。可粘贴目录路径后点扫描。")
    return {"path": json.loads(result.stdout)}


class TdxScans:
    def __init__(self):
        self.scans = OrderedDict()
        self.lock = Lock()

    def scan(self, value):
        inventory = TdxInventory(value)
        token = uuid4().hex
        with self.lock:
            self.scans[token] = inventory
            if len(self.scans) > 3:
                self.scans.popitem(last=False)
        return {"scan_id": token, **inventory.listing()}

    def get(self, token):
        with self.lock:
            item = self.scans.get(token)
        if item is None:
            raise ValueError("扫描结果已过期，请重新扫描目录")
        return item


def _date_column(frame):
    return next(key for key in ("datetime","date","updated_date") if key in frame)


def _subset(frame, limit):
    return json.loads(frame.tail(limit).to_json(orient="records", date_format="iso"))


def source_preview(inventory, symbol, kind, until=None):
    path = inventory.feeds.get(symbol, {}).get(kind)
    if path is None:
        raise ValueError("该条目不在本次扫描结果中")
    size = len(inventory.view_bytes[symbol]) if kind == "daily_view" else (
        None if kind in ("fundamentals","quote","intraday") else path.stat().st_size)
    info = {"source": path.relative_to(inventory.root).as_posix(), "bytes": size,
            "symbol": symbol, "kind": kind}
    try:
        frame = inventory.read(symbol, kind)
    except UnscaledPrice as exc:
        return {**info, "type":"native", "note":str(exc)}
    if frame is None:
        result = {**info, "type":"native", "note":"原生资料文件，导入后保留原始格式"}
        if path.suffix.lower() in (".txt",".cfg",".ini",".code",".name"):
            with path.open("rb") as fh:
                sample = fh.read(1536)
            if b"\0" not in sample:
                try:
                    text = sample.decode("utf-8-sig")
                except UnicodeDecodeError:
                    text = sample.decode("gb18030", errors="replace")
                result["text"] = text
        return result
    dates = frame[_date_column(frame)]
    window = frame
    if until:
        try:
            cutoff = pd.to_datetime(until, format="%Y-%m-%d", errors="raise").normalize()
        except (TypeError, ValueError) as exc:
            raise ValueError("预览日期必须为 YYYY-MM-DD") from exc
        window = frame.loc[dates.dt.normalize() <= cutoff]
    return {**info, "type": "bars" if "open" in frame and "datetime" in frame else
            "line" if kind == "intraday" else "table", "rows":len(frame),
            "first":str(dates.min()), "last":str(dates.max()), "days":dates.dt.normalize().nunique(),
            "preview":_subset(window, 240 if kind == "intraday" else 120)}


@contextmanager
def single_writer(root):
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".import.lock").open("a+b") as f:
        f.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise ValueError("此目录有另一项招商导入任务运行中") from exc
        yield


def save_snapshot(dest, symbol, kind, data, date):
    folder = dest / "cache_parts" / symbol / kind
    folder.mkdir(parents=True, exist_ok=True)
    tmp = folder / f".{uuid4().hex}.tmp"
    try:
        data.assign(symbol=symbol, source=f"tdx_{kind}").to_parquet(tmp, index=False)
        digest = hashlib.sha256(tmp.read_bytes()).hexdigest()
        path = folder / f"{date:%Y%m%d}_{digest[:24]}.parquet"
        if not path.exists():
            tmp.replace(path)
        return path.relative_to(dest).as_posix()
    finally:
        tmp.unlink(missing_ok=True)


def save_native(root, path, dest):
    relative = path.resolve().relative_to(root)
    folder = dest / "native_files" / relative.parent
    folder.mkdir(parents=True, exist_ok=True)
    tmp = folder / f".{uuid4().hex}.tmp"
    before = path.stat()
    digest = hashlib.sha256()
    try:
        with path.open("rb") as src, tmp.open("xb") as dst:
            for chunk in iter(lambda: src.read(1024*1024), b""):
                dst.write(chunk)
                digest.update(chunk)
        after = path.stat()
        if (before.st_size,before.st_mtime_ns) != (after.st_size,after.st_mtime_ns):
            raise ValueError("源文件正在更新，请稍后重新导入")
        out = folder / f"{path.stem}_{digest.hexdigest()[:24]}{path.suffix}"
        if not out.exists():
            tmp.replace(out)
        return out.relative_to(dest).as_posix()
    finally:
        tmp.unlink(missing_ok=True)


def _run(jobs, job_id, inventory, selection, dest):
    with single_writer(dest):
        report = dest / "import_reports" / f"{job_id}.csv"
        report.parent.mkdir(parents=True, exist_ok=True)
        totals = Counter()
        cancelled = False
        with report.open("x", encoding="utf-8-sig", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(["symbol","dataset","status","rows_in_source","first","last","trading_dates",
                             "max_calendar_step_days","output","note"])
            for i,(symbol,kinds) in enumerate(selection.items()):
                if jobs.is_cancel_requested(job_id):
                    cancelled = True
                    break
                references = {}
                for kind in kinds:
                    count, first, last, sessions, step, output, note = 0, "", "", 0, "", "", ""
                    try:
                        path = inventory.feeds.get(symbol, {}).get(kind)
                        if path is None:
                            raise FileNotFoundError("所选品种没有此项")
                        try:
                            frame = inventory.read(symbol, kind, references)
                        except UnscaledPrice as exc:
                            frame, note = None, str(exc)
                        if frame is None:
                            output = save_native(inventory.root, path, dest)
                            note = note or "保留原文件"
                            status = "native"
                        else:
                            dates = frame[_date_column(frame)]
                            if kind in ("daily", "daily_view"):
                                references[kind] = frame
                            if kind in BAR_FORMATS:
                                saved = save_kline_to_market_shard(frame, dest)
                                if not saved.ok:
                                    raise ValueError(saved.error)
                                output = saved.shard_path
                            else:
                                output = save_snapshot(dest, symbol, kind, frame, dates.iloc[-1])
                            count, first, last = len(frame), str(dates.min()), str(dates.max())
                            days = dates.dt.normalize().drop_duplicates()
                            sessions = len(days)
                            if sessions > 1:
                                step = int(days.diff().dt.days.max())
                            status = "imported"
                    except FileNotFoundError as exc:
                        status, note = "missing", str(exc)
                    except Exception as exc:
                        status, note = "failed", str(exc)
                        jobs.add_log(job_id, f"{symbol} {kind}: {note}", level="error")
                    writer.writerow([symbol,kind,status,count,first,last,sessions,step,output,note])
                    totals[status] += 1
                    if status == "imported":
                        totals["rows"] += count
                fh.flush()
                jobs.update_job(job_id, completed=i+1, total=len(selection), current=symbol, progress=(i+1)/len(selection),
                                saved_rows=totals["rows"], failed=totals["failed"])
        result = dict(imported=totals["imported"], native=totals["native"], missing=totals["missing"],
                      failed=totals["failed"], source_rows=totals["rows"], report=str(report), storage_root=str(dest))
        state = "completed"
        if cancelled:
            state = "cancelled"
        elif not (totals["imported"] or totals["native"]):
            state = "failed"
        elif totals["failed"] or totals["missing"]:
            state = "partial"
        jobs.update_job(job_id, status=state, result=result, message=f"导入结束：{state}")
        return result


def start_tdx_import(payload, jobs: JobManager, inventory=None):
    kinds = payload.get("datasets")
    if not isinstance(kinds, list) or not kinds or any(k not in KINDS for k in kinds):
        raise ValueError("请选择有效的数据种类")
    kinds = list(dict.fromkeys(kinds))
    if inventory is not None:
        selected = payload.get("selection")
        if not isinstance(selected,list) or not selected or any(not isinstance(s,str) or s not in inventory.feeds for s in selected):
            raise ValueError("请勾选本次扫描中要导入的条目")
        selection = {s:[k for k in inventory.feeds[s] if k.split(":",1)[0] in kinds] for s in selected}
        selection = {s:ks for s,ks in selection.items() if ks}
    else:
        inventory = TdxInventory(source_root(payload.get("source_root")))
        symbols = normalize_symbol_list(payload.get("symbols"))
        if not symbols and payload.get("symbols_file"):
            symbols = normalize_symbol_list(resolve_project_path(payload["symbols_file"]).read_text(encoding="utf-8-sig"))
        if any(not re.fullmatch(r"[A-Z0-9_-]{1,24}\.(SH|SZ|BJ|DS\d{1,3})", s) for s in symbols):
            raise ValueError("股票代码格式无效")
        selection = {s:kinds for s in symbols}
    if not selection:
        raise ValueError("请至少选择一个有对应数据的条目")
    dest = DESTINATION.resolve()
    if dest.is_relative_to(inventory.root) or inventory.root.is_relative_to(dest):
        raise ValueError("行情源与 PocketAgent 导入目录不得嵌套")
    with START_LOCK:
        if jobs.active_job("tdx_import"):
            raise ValueError("已有招商导入任务正在运行")
        job_id = jobs.create_job("tdx_import", title="招商本地行情导入")
        jobs.submit(job_id, _run, jobs, job_id, inventory, selection, dest)
    return {"job_id":job_id,"symbols":len(selection),"storage_root":str(dest)}


def preview_tdx_cache(symbol, kind):
    symbol = symbol.strip().upper()
    if not re.fullmatch(r"[A-Z0-9_-]{1,24}\.(SH|SZ|BJ|DS\d{1,3})", symbol) or kind not in CACHE_KINDS:
        raise ValueError("请选择有效的证券及缓存种类")
    folder = DESTINATION / "cache_parts" / symbol / kind
    newest = max(folder.glob("*.parquet"), key=lambda p:p.stat().st_mtime_ns, default=None)
    if newest is None:
        return {"file":None,"rows":0,"preview":[]}
    frame = pd.read_parquet(newest)
    return {"file":str(newest),"rows":len(frame),
            "preview":_subset(frame.drop(columns=["source","symbol"], errors="ignore"),10)}
