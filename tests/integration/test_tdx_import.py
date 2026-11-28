"""TDX source formats, slicing and checkpoint behavior through the dashboard service."""
import csv
import json
from pathlib import Path
import struct
import threading
import time
from urllib.request import ProxyHandler, Request, build_opener

import pandas as pd

from app_layer.backend import tdx_controller as ctl
from data_layer.tdx_inventory import TdxInventory
from app_layer.backend.jobs import JobManager
from app_layer.backend.server import DashboardServer, RequestHandler, ThreadingHTTPServer
from data_layer.storage.partitioned_storage import kline_shard_path
from data_layer.tdx_local import basic_records


SYMBOL = "002290.SZ"
DAY = 20261127


def make_source(root):
    local = root / "vipdoc/sz"
    for directory in ("lday", "fzline", "minline"):
        (local / directory).mkdir(parents=True)
    hist = local / "lday/sz002290.day"
    hist.write_bytes(struct.pack("<IIIIIfII", DAY, 1000, 1020, 975, 1000, 240000., 24000, 0))
    packed = (2026-2004)*2048+1127
    for folder, suffix, minute in [("fzline", "lc5", 575), ("minline", "lc1", 571)]:
        (local / folder / f"sz002290.{suffix}").write_bytes(
            struct.pack("<HHfffffII", packed, minute, 10., 10.2, 9.75, 10., 1000., 100, 0))
    cache = root / "T0002/cache"
    cache.mkdir(parents=True)
    # A dated view can contain header metadata and prices on a different basis.
    (cache / "sz002290.~~~day").write_bytes(struct.pack("<HIII", 1, DAY, 0, 1)
                                            + struct.pack("<IfffffII", DAY, 5., 5.1, 4.88, 5., 240000., 24000, 0))
    hq = root / "T0002/hq_cache"
    hq.mkdir()
    index = bytearray(50+360)
    struct.pack_into("<I", index, 42, DAY)
    index[50:56] = b"002290"
    (hq / "szs.tnf").write_bytes(index)
    minutes = [*range(570,690), *range(780,900)]
    (hq / "sz.tfz").write_bytes(struct.pack("<BI", 1, 5) + b"".join(
        struct.pack("<HffIIII", m, 10., 10., 1, 0, 0, 0) for m in minutes))
    quote = bytearray(150)
    struct.pack_into("<5f", quote, 4, 9.9, 10., 10.2, 9.75, 10.)
    struct.pack_into("<I", quote, 32, 240)
    struct.pack_into("<f", quote, 40, 240000.)
    (hq / "sz.tcu").write_bytes(quote)
    return hist


def run(jobs, source, kinds, syms=SYMBOL):
    response = ctl.start_tdx_import({"source_root": str(source), "symbols": syms, "datasets": kinds}, jobs)
    deadline = time.monotonic()+15
    while time.monotonic() < deadline:
        job = jobs.get_job(response["job_id"])
        if job["status"] not in ("queued","running"):
            return job
        time.sleep(0.025)
    raise AssertionError("Import did not finish")


def test_formats_rerun_and_failed_file_isolation(tmp_path, monkeypatch):
    source = tmp_path / "source"
    dest = tmp_path / "imported"
    monkeypatch.setattr(ctl, "DESTINATION", dest)
    hist = make_source(source)
    jobs = JobManager()
    try:
        for _ in range(2):
            job = run(jobs, source / "vipdoc", [k for k in ctl.KINDS if k != "other"])
            assert job["status"] == "partial", job
            assert job["result"]["imported"] == 6 and job["result"]["missing"] == 1
            assert len(list((dest/"cache_parts").rglob("*.parquet"))) == 3
        for freq, minute in [("daily",0), ("5min",35), ("1min",31)]:
            frame = pd.read_parquet(kline_shard_path(dest, symbol=SYMBOL, freq=freq, adjust="none"))
            assert len(frame) == 1 and frame.iloc[0].close == 10
            assert frame.iloc[0].datetime.minute == minute
        cache = ctl.preview_tdx_cache(SYMBOL, "daily_view")
        assert cache["preview"][0]["close"] == 5 and cache["preview"][0]["adjust"] == "unknown"
        points = ctl.preview_tdx_cache(SYMBOL, "intraday")
        assert points["rows"] == 240 and "high" not in points["preview"][0]
        assert points["preview"][-1]["volume_lots"] == 1
        assert ctl.preview_tdx_cache(SYMBOL, "quote")["preview"][0]["volume_lots"] == 240
        minute_file = source / "vipdoc/sz/fzline/sz002290.lc5"
        minute_file.write_bytes(minute_file.read_bytes()+b"x")
        with hist.open("ab") as fh:
            fh.write(struct.pack("<IIIIIfII", 20261130, 1000, 1030, 990, 1010, 100., 10, 0))
        job = run(jobs, source, ["daily","5min"])
        assert job["status"] == "partial" and job["result"]["failed"] == 1
        with Path(job["result"]["report"]).open(encoding="utf-8-sig") as f:
            statuses = {r["dataset"]:r["status"] for r in csv.DictReader(f)}
        assert statuses == {"daily":"imported","5min":"failed"}
        assert len(pd.read_parquet(kline_shard_path(dest,symbol=SYMBOL,freq="daily",adjust="none"))) == 2
        assert len(pd.read_parquet(kline_shard_path(dest,symbol=SYMBOL,freq="5min",adjust="none"))) == 1
    finally:
        jobs.shutdown()


def test_bad_slot_cannot_be_attached_to_another_stock(tmp_path, monkeypatch):
    source = tmp_path / "source"
    make_source(source)
    tfz = source / "T0002/hq_cache/sz.tfz"
    raw = bytearray(tfz.read_bytes())
    struct.pack_into("<f", raw, len(raw)-24, 21.)
    tfz.write_bytes(raw)
    monkeypatch.setattr(ctl, "DESTINATION", tmp_path / "data")
    jobs = JobManager()
    try:
        job = run(jobs, source, ["intraday"])
        assert job["status"] == "failed"
        assert not list(ctl.DESTINATION.rglob("*.parquet"))
    finally:
        jobs.shutdown()


def test_changing_view_date_keeps_both_snapshots_without_formal_bars(tmp_path, monkeypatch):
    source = tmp_path / "source"
    make_source(source)
    dest = tmp_path / "dest"
    monkeypatch.setattr(ctl, "DESTINATION", dest)
    jobs = JobManager()
    try:
        assert run(jobs, source, ["daily_view"])["status"] == "completed"
        cache = source / "T0002/cache/sz002290.~~~day"
        raw = bytearray(cache.read_bytes())
        struct.pack_into("<I", raw, 14, 20240603)
        cache.write_bytes(raw)
        assert run(jobs, source, ["daily_view"])["status"] == "completed"
        versions = list((dest / "cache_parts" / SYMBOL / "daily_view").glob("*.parquet"))
        assert len(versions) == 2
        assert {p.name[:8] for p in versions} == {"20240603", "20261127"}
        assert not (dest / "market_parts").exists()
    finally:
        jobs.shutdown()


def test_basic_record_widths_and_deleted_records(tmp_path):
    fields = [("SC",1), ("GPDM",6), ("GXRQ",8), ("LTAG",8), ("ZGB",8)]
    size = sum(w for _,w in fields)+1
    header = bytearray(33+32*len(fields))
    header[0] = 3
    struct.pack_into("<IHH",header,4,2,len(header),size)
    for i,(k,w) in enumerate(fields):
        p = 32+i*32
        header[p:p+len(k)] = k.encode()
        header[p+11] = ord("C")
        header[p+16] = w
    header[-1] = 13
    row = b"000229020261027  123.45  456.78"
    assert len(row)+1 == size
    path = tmp_path / "base.dbf"
    path.write_bytes(header+b" "+row+b"*"+row+b"\x1a")
    actual = basic_records(path,{SYMBOL})[SYMBOL]
    assert actual["GPDM"] == "002290" and actual["LTAG"] == "123.45"


def test_http_import_from_symbol_file_and_cache_preview(tmp_path, monkeypatch):
    source = tmp_path / "client"
    make_source(source)
    symbols_file = tmp_path / "symbols.txt"
    symbols_file.write_text("# research pool\n002290.SZ\n002290.SZ\n", encoding="utf-8-sig")
    dest = tmp_path / "shards"
    monkeypatch.setattr(ctl, "DESTINATION", dest)
    app = DashboardServer(research_root=tmp_path / "research")
    server = ThreadingHTTPServer(("127.0.0.1", 0), RequestHandler)
    server.app_state = app
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    origin = f"http://127.0.0.1:{server.server_port}"
    opener = build_opener(ProxyHandler({}))
    try:
        payload = {"source_root": str(source), "symbols_file": str(symbols_file), "datasets": ["daily","intraday"]}
        request = Request(origin + "/api/data/tdx/import", data=json.dumps(payload).encode(),
                          headers={"Content-Type":"application/json"})
        with opener.open(request) as response:
            assert response.status == 202
            started = json.load(response)["data"]
        assert started["symbols"] == 1
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            with opener.open(origin + "/api/jobs/" + started["job_id"]) as response:
                job = json.load(response)["job"]
            if job["status"] not in {"queued", "running"}:
                break
            time.sleep(0.03)
        assert job["status"] == "completed" and job["result"]["imported"] == 2
        with opener.open(origin + "/api/data/tdx/cache?symbol=002290.SZ&dataset=intraday") as response:
            cache = json.load(response)["data"]
        assert cache["rows"] == 240 and len(cache["preview"]) == 10
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        app.jobs.shutdown()


def test_scan_preview_select_and_raw_archive(tmp_path, monkeypatch):
    source = tmp_path / "client"
    sample = make_source(source)
    sibling = sample.with_name("sz000001.day")
    sibling.write_bytes(sample.read_bytes())
    other = source / "vipdoc/cw/binary.dat"
    other.parent.mkdir()
    other.write_bytes(b"native-financial-sample")
    dest = tmp_path / "output"
    monkeypatch.setattr(ctl, "DESTINATION", dest)
    scans = ctl.TdxScans()
    scanned = scans.scan(source / "vipdoc")
    inv = scans.get(scanned["scan_id"])
    items = {r["symbol"]:r for r in scanned["items"]}
    assert set(items[SYMBOL]["kinds"]) == {"daily","1min","5min","daily_view","intraday","quote"}
    assert "000001.SZ" in items and "@vipdoc/cw/binary.dat" in items
    # Browsing another date may clear this file while the preview is open.
    (source/"T0002/cache/sz002290.~~~day").write_bytes(b"")
    assert ctl.source_preview(inv, SYMBOL, "intraday")["rows"] == 240
    assert ctl.source_preview(inv, SYMBOL, "daily_view")["type"] == "bars"
    assert ctl.source_preview(inv, SYMBOL, "daily_view", "2020-01-01")["preview"] == []
    refreshed = TdxInventory(source)
    assert refreshed.empty_files == 1 and "daily_view" not in refreshed.feeds[SYMBOL]
    assert ctl.source_preview(inv, "@vipdoc/cw/binary.dat", "other")["type"] == "native"
    assert not dest.exists()
    jobs = JobManager()
    try:
        import pytest
        for bad in ([], ["not_in_this_scan"]):
            with pytest.raises(ValueError):
                ctl.start_tdx_import({"datasets":["daily"],"selection":bad}, jobs, inv)
        job_id = ctl.start_tdx_import({"selection":[SYMBOL,"@vipdoc/cw/binary.dat"],
                                       "datasets":["daily","other"]}, jobs, inv)["job_id"]
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            job = jobs.get_job(job_id)
            if job["status"] not in {"queued", "running"}:
                break
            time.sleep(0.03)
        assert job["status"] == "completed" and job["result"]["native"] == 1
        assert len(list((dest/"market_parts").rglob("*.parquet"))) == 1
        assert not list(dest.rglob("000001_SZ"))
        assert next((dest/"native_files").rglob("*.dat")).read_bytes() == other.read_bytes()
    finally:
        jobs.shutdown()


def test_etf_keeps_price_precision_and_unknown_scale_keeps_native(tmp_path):
    source = tmp_path / "client"
    make_source(source)
    daily = source / "vipdoc/sh/lday/sh510300.day"
    minute = source / "vipdoc/sh/fzline/sh510300.lc5"
    daily.parent.mkdir(parents=True)
    minute.parent.mkdir(parents=True)
    daily.write_bytes(b"".join(struct.pack("<IIIIIfII",20261100+day,4003,4003,4003,4003,20000.,5000,0)
                               for day in (26,27)))
    unknown = daily.with_name("sh510301.day")
    unknown.write_bytes(daily.read_bytes())
    minute.write_bytes(b"".join(struct.pack("<HHfffffII",(2026-2004)*2048+1100+day,900,
                                           4.003,4.003,4.003,4.003,20000.,5000,0) for day in (26,27)))
    inv = TdxInventory(source)
    assert inv.read("510300.SH","daily").close.tolist() == [4.003,4.003]
    assert ctl.source_preview(inv,"510301.SH","daily")["type"] == "native"
