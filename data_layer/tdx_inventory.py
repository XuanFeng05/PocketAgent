"""Inventory public market data folders. Discovery and preview never write to disk."""
from __future__ import annotations

from collections import Counter
import os
from pathlib import Path
import re
import struct

import numpy as np
import pandas as pd

from data_layer.tdx_local import BAR_FORMATS, CACHE_KINDS, MarketCache, basic_records, read_bars, snapshot_bytes

KINDS = (*BAR_FORMATS, *CACHE_KINDS, "other")
CACHE_DIRS = ("cache", "ds_cache", "zst_cache", "hq_cache", "ext_cache", "bdhq_cache", "cw_cache")
ASHARE = re.compile(r"(?:(?:60[0135]|688)\d{3}\.SH|(?:00[0123]|30\d)\d{3}\.SZ|(?:[48]\d{5}|92\d{4})\.BJ)")
VENUES = {"0":"SZ", "1":"SH", "2":"BJ"}


def source_root(value):
    if not str(value or "").strip():
        raise ValueError("请选择招商安装目录或 vipdoc 目录")
    root = Path(value).expanduser().resolve()
    if root.name.lower() == "vipdoc":
        root = root.parent
    if not (root / "vipdoc").is_dir():
        raise ValueError("所选路径没有 vipdoc 目录")
    return root


def _symbol(stem, extended):
    m = re.fullmatch(r"(sh|sz|bj)(\d{6})", stem, re.I)
    if m:
        return f"{m[2]}.{m[1].upper()}"
    m = re.fullmatch(r"(\d{1,3})#([a-zA-Z0-9_-]{1,24})", stem)
    if m:
        market = "DS"+m[1] if extended else VENUES.get(m[1], "DS"+m[1])
        return f"{m[2].upper()}.{market}"
    return None


def market_files(root, folder):
    if not folder.is_dir() or not folder.resolve().is_relative_to(root):
        return
    for base, dirs, files in os.walk(folder, followlinks=False):
        parent = Path(base)
        dirs[:] = [d for d in dirs if (parent / d).resolve().is_relative_to(root)]
        for name in files:
            path = parent / name
            if not path.is_symlink():
                yield path


class UnscaledPrice(ValueError):
    """A native file remains usable even if the price unit cannot be verified."""


class TdxInventory:
    def __init__(self, source):
        self.root = source_root(source)
        self.feeds = {}
        self.names = {}
        self.errors = []
        self.basic = {}
        self.markets = {}
        self.view_bytes = {}
        self.empty_files = 0
        self._discover()

    def add(self, symbol, kind, path):
        self.feeds.setdefault(symbol, {})[kind] = path

    def _native(self, path, symbol=None):
        relative = path.relative_to(self.root).as_posix()
        if symbol:
            self.add(symbol, "other:" + relative, path)
        else:
            self.add("@" + relative, "other", path)

    def _discover(self):
        vip, system = self.root / "vipdoc", self.root / "T0002"
        formats = {(sub, ext): kind for kind, (sub, ext, _) in BAR_FORMATS.items()}
        for p in market_files(self.root, vip):
            if not p.stat().st_size:
                self.empty_files += 1
                continue
            parts = p.relative_to(vip).parts
            symbol = _symbol(p.stem, len(parts) > 0 and parts[0].lower() == "ds")
            kind = formats.get((p.parent.name.lower(), p.suffix.lower()))
            market = parts[0].lower()
            if (symbol and kind and len(parts) == 3 and
                    (market == "ds" and ".DS" in symbol or market.upper() == symbol.split(".")[-1])):
                self.add(symbol, kind, p)
            else:
                self._native(p, symbol)

        for folder in CACHE_DIRS:
            for p in market_files(self.root, system / folder):
                try:
                    if not p.stat().st_size:
                        self.empty_files += 1
                        continue
                except FileNotFoundError:
                    continue
                symbol = _symbol(p.stem, folder == "ds_cache")
                if folder in ("cache","ds_cache") and p.suffix.lower() == ".~~~day" and symbol:
                    try:
                        contents = snapshot_bytes(p)
                    except (OSError, ValueError) as exc:
                        self.errors.append(f"{p.name}：{exc}")
                        continue
                    if not contents:
                        self.empty_files += 1
                        continue
                    self.view_bytes[symbol] = contents
                    self.add(symbol, "daily_view", p)
                else:
                    self._native(p, symbol)

        hq = system / "hq_cache"
        if not hq.resolve().is_relative_to(self.root):
            self.errors.append("行情索引目录指向已选源目录以外，未读取")
            return
        for market in ("sh", "sz", "bj"):
            try:
                cache = MarketCache(hq, market, ("quote","intraday"))
                self.markets[market] = cache
                for code, slot in cache.slots.items():
                    if slot < 0 or not re.fullmatch(rb"\d{6}", code):
                        continue
                    symbol = f"{code.decode()}.{market.upper()}"
                    if cache.names[code]:
                        self.names[symbol] = cache.names[code]
                    for kind, suffix in (("intraday","tfz"), ("quote","tcu")):
                        raw = cache.data.get(kind)
                        if raw is None:
                            continue
                        if kind == "intraday":
                            present = len(raw) >= cache.count*5 and raw[slot*5] == 1
                        else:
                            present = len(raw) == cache.count*150 and struct.unpack_from("<f", raw, slot*150+20)[0] > 0
                        if present:
                            self.add(symbol, kind, hq / f"{market}.{suffix}")
                if "intraday" in cache.data and len(cache.data["intraday"]) < cache.count*5:
                    self.errors.append(f"{market}.tfz 索引不完整，可在公共文件中保留原文件")
                if "quote" in cache.data and len(cache.data["quote"]) != cache.count*150:
                    self.errors.append(f"{market}.tcu 布局不匹配，可在公共文件中保留原文件")
            except (OSError, ValueError) as exc:
                self.errors.append(f"{market} 共享缓存：{exc}")
        dbf = hq / "base.dbf"
        if dbf.is_file() and dbf.resolve().is_relative_to(self.root):
            try:
                self.basic = basic_records(dbf)
                for symbol in self.basic:
                    self.add(symbol, "fundamentals", dbf)
            except (OSError, ValueError) as exc:
                self.errors.append(f"base.dbf：{exc}")

    def listing(self):
        counts = Counter(kind.split(":", 1)[0] for feeds in self.feeds.values() for kind in feeds)
        return {
            "source_root": str(self.root), "counts": dict(counts), "warnings": self.errors,
            "empty_files": self.empty_files,
            "items": [{"symbol": key, "name": self.names.get(key, ""), "kinds": list(feeds)}
                      for key, feeds in sorted(self.feeds.items())],
        }

    def _price_scale(self, symbol):
        if ASHARE.fullmatch(symbol) and not (symbol.endswith(".SZ") and
               ("001001" <= symbol[:6] <= "001199" or "309800" <= symbol[:6] <= "309999")):
            return 100
        # Funds, B shares and repos can have different price divisors. Match native
        # daily closes with independently stored floating-point minute closes.
        files = self.feeds[symbol]
        minute = files.get("5min") or files.get("1min")
        if not minute:
            raise UnscaledPrice("缺少同证券分钟行情，日线保留原生整数价格")
        raw_day = snapshot_bytes(files["daily"])
        if not raw_day or len(raw_day) % 32:
            raise ValueError("Invalid daily file length")
        raw = snapshot_bytes(minute)
        if not raw or len(raw) % 32:
            raise ValueError("Invalid minute reference length")
        daily = np.frombuffer(raw_day, dtype="<u4").reshape(-1,8)
        closes = dict(zip(daily[:,0], daily[:,4]))
        reference = np.frombuffer(raw, dtype=np.dtype([("d","<u2"),("t","<u2"),("rest","V12"),("c","<f4"),("unused","V12")]))
        for_scale = []
        for bar in reversed(reference[reference["t"] == 900]):
            stamp = int(bar["d"])
            target = closes.get((2004 + stamp//2048)*10000 + stamp%2048)
            if target and float(bar["c"]) > 0:
                for_scale.append((int(target),float(bar["c"])))
                if len(for_scale) == 20:
                    break
        scales = [s for s in (1,10,100,1000,10000) if len(for_scale)>=2 and
                  all(abs(x-y*s) <= max(0.51, abs(x)*0.000001) for x,y in for_scale)]
        if len(scales) != 1:
            raise UnscaledPrice("本机重叠行情无法确认日线价格单位，保留原文件")
        return scales[0]

    def read(self, symbol, kind, references=None):
        """Read the same decoded data for chart preview and permanent import."""
        path = self.feeds[symbol][kind]
        if not path.resolve().is_relative_to(self.root):
            raise ValueError("文件已移动到所选行情目录之外")
        if kind == "other" or kind.startswith("other:"):
            return None
        if kind in BAR_FORMATS or kind == "daily_view":
            ds = ".DS" in symbol
            scale = self._price_scale(symbol) if kind == "daily" and not ds else 1
            # Float prices retain sub-cent precision for non-A-share instruments.
            try:
                return read_bars(path, symbol, kind, daily_scale=scale, decimals=2 if ASHARE.fullmatch(symbol) else 6,
                                 float_day=(ds and kind == "daily"),
                                 data=self.view_bytes.get(symbol) if kind == "daily_view" else None)
            except ValueError as exc:
                if ds:
                    raise UnscaledPrice(f"扩展市场记录布局或价格未验证，保留原文件：{exc}") from exc
                raise
        if kind == "fundamentals":
            from decimal import Decimal
            rec = self.basic[symbol]
            date = pd.to_datetime(rec["GXRQ"], format="%Y%m%d")
            if pd.isna(date):
                raise ValueError("基础资料缺少更新日期")
            df = pd.DataFrame([rec]).assign(updated_date=date)
            for field, col in (("LTAG","float_a_shares"),("ZGB","total_shares")):
                df[col] = pd.array([int(Decimal(rec[field])*10000) if rec[field] else None], dtype="Int64")
            return df
        code, market = symbol.split(".")
        cache = self.markets[market.lower()]
        reference = None
        for key in ("daily","daily_view"):
            if key not in self.feeds[symbol]:
                continue
            if references is not None and key in references:
                df = references[key]
            else:
                df = self.read(symbol, key)
            matches = df.loc[df["datetime"] == cache.date]
            if not matches.empty:
                reference = matches.iloc[-1]
                break
        frame = cache.frame(code, kind, reference)
        if frame is None:
            raise FileNotFoundError("缓存记录已不存在")
        return frame
