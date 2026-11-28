"""Read local TongdaXin A-share bars and the observed Windows quote-cache formats."""
from __future__ import annotations

import math
import struct
from pathlib import Path

import numpy as np
import pandas as pd


PRICES = ["open", "high", "low", "close"]
BAR_FORMATS = {
    "daily": ("lday", ".day", "<IIIIIfII"),
    "1min": ("minline", ".lc1", "<HHfffffII"),
    "5min": ("fzline", ".lc5", "<HHfffffII"),
}
CACHE_KINDS = ("daily_view", "intraday", "quote", "fundamentals")


def snapshot_bytes(path: Path) -> bytes:
    before = path.stat()
    data = path.read_bytes()
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns) or len(data) != after.st_size:
        raise ValueError(f"{path.name} changed during read; retry after the client finishes writing")
    return data


def _dates(values):
    return pd.to_datetime(values.astype(str), format="%Y%m%d", errors="raise")


def read_bars(path: Path, symbol: str, kind: str, *, daily_scale=100, decimals=2, float_day=False, data=None) -> pd.DataFrame:
    if data is None:
        data = snapshot_bytes(path)
    cache = kind == "daily_view"
    if cache:
        if len(data) < 14:
            raise ValueError("Incomplete daily view header")
        version, _, mode, count = struct.unpack_from("<HIII", data)
        if version != 1 or mode != 0 or len(data) != 14 + count * 32:
            raise ValueError("Unsupported daily view format")
        data = data[14:]
        layout = "<IfffffII"
    else:
        layout = "<IfffffII" if kind == "daily" and float_day else BAR_FORMATS[kind][2]
    if not data or len(data) % 32:
        raise ValueError(f"Empty or truncated {path.name}")
    minute = kind in ("1min", "5min")
    columns = ["date", *(["minute"] if minute else []), *PRICES, "amount", "volume", "reserved"]
    frame = pd.DataFrame.from_records(struct.iter_unpack(layout, data), columns=columns)
    date = frame.pop("date")
    if minute:
        md = date % 2048
        date = (2004 + date // 2048) * 10000 + md
        minute_of_day = frame.pop("minute")
        if not minute_of_day.between(0, 1439).all():
            raise ValueError("Invalid bar time")
        if kind == "5min" and (minute_of_day % 5 != 0).any():
            raise ValueError("Invalid 5-minute timestamp")
        stamps = _dates(date) + pd.to_timedelta(minute_of_day, unit="min")
    else:
        stamps = _dates(date)
    if stamps.duplicated().any() or not stamps.is_monotonic_increasing:
        raise ValueError("Duplicate or unordered timestamps")
    if kind == "daily" and not float_day:
        frame[PRICES] = frame[PRICES] / daily_scale
    frame[PRICES] = frame[PRICES].round(decimals)
    if not np.isfinite(frame[PRICES + ["amount"]].to_numpy()).all() or (frame["amount"] < 0).any():
        raise ValueError("Nonfinite or negative bar data")
    if ((frame["low"] <= 0) | (frame["low"] > frame[["open", "close"]].min(axis=1))
            | (frame["high"] < frame[["open", "close"]].max(axis=1))).any():
        raise ValueError("Invalid OHLC bounds")
    frame = frame.drop(columns="reserved")
    return frame.assign(datetime=stamps, symbol=symbol, freq="daily" if cache else kind,
                        adjust="unknown" if cache else "none", source="tdx_view" if cache else "tdx")


def basic_records(path: Path, wanted: set[str] | None = None) -> dict:
    data = snapshot_bytes(path)
    if len(data) < 33 or data[0] != 3:
        raise ValueError("Unsupported base.dbf header")
    count, header, size = struct.unpack_from("<IHH", data, 4)
    if header < 33 or (header - 33) % 32 or len(data) < header + count * size or data[header-1] != 13:
        raise ValueError("Truncated or unsupported base.dbf")
    fields = {}
    pos = 1
    for i in range(32, header-1, 32):
        label = data[i:i+11].split(b"\0", 1)[0].decode("ascii")
        width = data[i+16]
        fields[label] = slice(pos, pos+width)
        pos += width
    if pos != size or not {"SC", "GPDM", "GXRQ", "LTAG", "ZGB"} <= fields.keys():
        raise ValueError("Unsupported base.dbf columns")
    records = {}
    for i in range(header, header + size * count, size):
        row = data[i:i+size]
        if row[:1] == b"*":
            continue
        market = {b"0": "SZ", b"1": "SH", b"2": "BJ"}.get(row[fields["SC"]].strip())
        if not market:
            continue
        symbol = f"{row[fields['GPDM']].decode('ascii').strip()}.{market}"
        if wanted is None or symbol in wanted:
            if symbol in records:
                raise ValueError(f"Duplicate base.dbf record for {symbol}")
            records[symbol] = {k: row[v].decode("gbk").strip() or None for k, v in fields.items()}
    return records


class MarketCache:
    """Read each market-wide index and payload once per import, with consistent file versions."""

    def __init__(self, folder: Path, market: str, kinds):
        files = {"tnf": folder / f"{market}s.tnf"}
        for key, suffix in (("intraday", "tfz"), ("quote", "tcu")):
            if key in kinds:
                files[key] = folder / f"{market}.{suffix}"
        if any(p.is_symlink() for p in files.values()):
            raise ValueError("Shared market cache contains a symbolic link")
        stamp = {key: (p.stat().st_size, p.stat().st_mtime_ns) for key, p in files.items() if p.exists()}
        self.data = {key: snapshot_bytes(files[key]) for key in stamp}
        for key, version in stamp.items():
            st = files[key].stat()
            if (st.st_size, st.st_mtime_ns) != version:
                raise ValueError("Market cache changed during read")
        self.slots = {}
        self.names = {}
        self.count = 0
        if "tnf" not in self.data:
            if self.data:
                raise ValueError("Missing TNF code index for shared market cache")
            return
        tnf = self.data.pop("tnf")
        if len(tnf) < 50 or (len(tnf)-50) % 360:
            raise ValueError("Unsupported TNF code index layout")
        self.count = (len(tnf)-50)//360
        self.date = pd.to_datetime(str(struct.unpack_from("<I", tnf, 42)[0]), format="%Y%m%d")
        for pos in range(50, len(tnf), 360):
            code = tnf[pos:pos+6]
            self.slots[code] = -1 if code in self.slots else (pos-50)//360
            self.names[code] = tnf[pos+31:pos+62].split(b"\0",1)[0].decode("gbk", errors="replace").strip()

    def frame(self, code: str, kind: str, reference: pd.Series | None):
        slot = self.slots.get(code.encode("ascii"))
        raw = self.data.get(kind)
        if slot is None or raw is None:
            return None
        if slot < 0:
            raise ValueError("Ambiguous security code in the market cache index")
        if kind == "intraday":
            table_size = self.count * 5
            if len(raw) < table_size:
                raise ValueError("Truncated TFZ index")
            flag, pos = struct.unpack_from("<BI", raw, slot*5)
            if not flag:
                return None
            if flag != 1 or pos < table_size or pos+6240 > len(raw) or (pos-table_size) % 6240:
                raise ValueError("Unsupported TFZ slot")
            points = list(struct.iter_unpack("<HffIIII", raw[pos:pos+6240]))
            if [row[0] for row in points] != [*range(570, 690), *range(780, 900)]:
                raise ValueError("Unsupported or incomplete TFZ time grid")
            result = pd.DataFrame([p[:4] for p in points], columns=["minute", "price", "average_price", "volume_lots"])
            result.insert(0, "datetime", self.date + pd.to_timedelta(result.pop("minute"), unit="min"))
            if not np.isfinite(result[["price","average_price"]].to_numpy()).all() or (result[["price","average_price"]] <= 0).any().any():
                raise ValueError("Incomplete intraday cache")
            result["price"] = result["price"].round(2)
            close = result["price"].iloc[-1]
            hands = result["volume_lots"].sum()
        else:
            if len(raw) != self.count * 150:
                raise ValueError("Unsupported TCU snapshot layout")
            pos = slot * 150
            prev, o, h, low, close = struct.unpack_from("<5f", raw, pos+4)
            if not any((prev, o, h, low, close)):
                return None
            hands = struct.unpack_from("<I", raw, pos+32)[0]
            amount = struct.unpack_from("<f", raw, pos+40)[0]
            if (not all(math.isfinite(x) for x in (prev,o,h,low,close,amount)) or
                    min(prev,low) <= 0 or amount < 0 or not low <= min(o,close) <= max(o,close) <= h):
                raise ValueError("Invalid quote snapshot")
            result = pd.DataFrame([[self.date, prev, o, h, low, close, hands, amount]],
                                  columns=["date","previous_close",*PRICES,"volume_lots","amount"])
            result[["previous_close", *PRICES]] = result[["previous_close", *PRICES]].round(2)
        # Shared cache slots have no independent date/code. Check the index mapping
        # against the actual daily bar before attributing the payload to this date.
        if reference is None or abs(reference["close"]-close) >= 0.005 or abs(reference["volume"]-int(hands)*100) >= 100:
            raise ValueError("Shared cache does not match a dated daily reference")
        if kind == "quote":
            quote_prices = result[PRICES].iloc[0].to_numpy(dtype=float)
            if (not np.allclose(quote_prices, reference[PRICES].to_numpy(dtype=float), atol=0.005, rtol=0)
                    or not math.isclose(amount, reference["amount"], rel_tol=1e-5, abs_tol=1)):
                raise ValueError("Quote OHLC/amount differ from the dated daily reference")
        elif reference["volume"] > 0:
            vwap = reference["amount"] / reference["volume"]
            if abs(result["average_price"].iloc[-1] - vwap) > 0.01:
                raise ValueError("Intraday average price differs from the dated daily reference")
        return result
