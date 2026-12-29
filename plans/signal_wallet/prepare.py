"""Build private price/signal cache for the offline page replay, in stock-major order."""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"

import numpy as np
import pandas as pd
from app_layer.backend.signal_controller import (
    library, _parquet, closed_periods, validate_prices, FIELDS, OHLC,
)
from strategy_layer.technical_signal import daily_signals

OUT = ROOT / "runtime_layer/reports/signal_wallet_20261127"
# Each bar: raw open, raw close, adjusted units per raw share, ATR at original close,
# lag-free 20-bar turnover proxy, action code, open gap vs prior adjusted close.
CODES = {"none": 0, "buy": 1, "hold": 2, "trim": 3, "exit": 4}
WIDTH = 7


def pack(rows, dates, d, raw, lo):
    if d.empty:
        return (0, 0)
    validate_prices(d)
    # Homogeneous price rules: one fixed basis per history. Restore the page's
    # original-price anchor before applying rounding, lots, costs and risk.
    q = d.copy()
    q.index += pd.Timedelta(hours=15)
    s = daily_signals(q, closed_periods(q, library().calendar, "W-FRI"))
    r = raw.reindex(d.index)
    factor = r.close / d.close
    ok = np.isclose(d[OHLC].to_numpy()*factor.to_numpy()[:, None],
                    r[OHLC].to_numpy(), atol=1e-6, rtol=1e-4).all(axis=1)
    ok &= np.isfinite(factor) & (factor > 0)
    sel = d.index >= lo
    ix = dates.get_indexer(d.index)
    sel &= (ix >= 0)
    take = sel & ok.to_numpy()
    mask = ix[take]
    rows[mask, 0] = r.open.to_numpy()[take]
    rows[mask, 1] = r.close.to_numpy()[take]
    rows[mask, 2] = factor.to_numpy()[take]
    atr = s.atr.to_numpy()[take] * factor.to_numpy()[take]
    rows[mask, 3] = np.round(atr, 5)
    amount = (r.close * d.volume).rolling(20, min_periods=1).mean()
    rows[mask, 4] = amount.to_numpy()[take]
    rows[mask, 5] = s.signal.map(CODES).to_numpy()[take]
    rows[mask, 6] = (d.open/d.close.shift()-1).fillna(0).to_numpy()[take]
    return int(take.sum()), int(sel.sum() - take.sum())


def batch(bounds):
    l = library()
    a, b = l.panels
    dates = b.dates
    start, end = bounds
    data = np.zeros((end-start, len(dates), WIDTH), dtype="<f8")
    info = []
    for j, sym in enumerate(list(a.ids)[start:end], start):
        rows = data[j-start]
        p = b if a.arr["flags"][j, -len(dates)] == 2 else a
        valid = p.arr["volume"][j] > 0
        d = pd.DataFrame({k:p.arr[k][j,valid] for k in FIELDS}, index=p.dates[valid])
        n, bad = pack(rows, dates, d, _parquet(l.files[sym]), dates[0])
        blocked = np.flatnonzero(p.arr["flags"][j,-len(dates):] == 2)
        fallback = False
        if len(blocked):
            i = blocked[0]
            rows[i:, 5] = -1
            alt = l.fallback.get(sym)
            if alt and alt.with_name("daily_none.parquet").exists():
                d2 = _parquet(alt)
                # Retire the first series at quarantine; allow a fresh position
                # only on a later day with independently matched quotes.
                if i+1 < len(dates):
                    m, err = pack(rows, dates, d2[d2.volume>0],
                                  _parquet(alt.with_name("daily_none.parquet")), dates[i+1])
                    n += m
                    bad += err
                    fallback = m > 0
                    if fallback:
                        # Once on the alternate series, a missing date is a gap.
                        first = np.flatnonzero(rows[i+1:, 1] > 0)[0]+i+1
                        rows[first:,5] = np.maximum(0, rows[first:,5])
        info.append([sym, n, bad, p is b, bool(len(blocked)), fallback])
    with (OUT/"bars.bin").open("r+b") as f:
        f.seek(start*len(dates)*WIDTH*8)
        data.tofile(f)
    return info


def main():
    l = library()
    a,b = l.panels
    assert a.ids==b.ids and a.dates[-len(b.dates):].equals(b.dates)
    assert b.dates[-1] == pd.Timestamp("2026-11-27") and l.end == b.dates[-1]
    assert list(a.ids.values()) == list(range(len(a.ids)))
    OUT.mkdir(exist_ok=True,parents=True)
    n = len(a.ids)
    with (OUT/"bars.bin").open("wb") as f:
        f.truncate(n*len(b.dates)*WIDTH*8)
    info = []
    chunks = [(j,min(n,j+32)) for j in range(0,n,32)]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for i, result in enumerate(pool.map(batch, chunks)):
            info += result
            if i % 15 == 0:
                print(len(info), "of", n, flush=True)
    meta = dict(dates=b.dates.strftime("%Y-%m-%d").tolist(), width=WIDTH,
                symbols=list(a.ids), codes=CODES)
    (OUT/"bars.json").write_text(json.dumps(meta),encoding="utf8")
    df = pd.DataFrame(info,columns="symbol matched unpaired shorter blocked fallback".split())
    df.to_csv(OUT/"sources.csv",index=False)
    print(df.iloc[:,1:].sum(),flush=True)


if __name__ == "__main__":
    from app_layer.research_storage import study_command

    with study_command(OUT):
        main()
