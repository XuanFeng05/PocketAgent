"""Reproduce historical signal types using the same panel selection as signal_wallet."""
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import json

for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key]="1"
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from app_layer.backend.signal_controller import library, closed_periods, FIELDS, _parquet
from strategy_layer.technical_signal import daily_signals, FEE

WALLET = ROOT/"runtime_layer/reports/signal_wallet_20261127"
OUT = WALLET.parent/"entry_study_20261127"


def inputs():
    meta = json.loads((WALLET/"bars.json").read_text(encoding="utf8"))
    names, dates = meta["symbols"], pd.DatetimeIndex(pd.to_datetime(meta["dates"]))
    assert meta["codes"]["buy"]==1 and meta["width"]==7 and dates[-1]==pd.Timestamp("2026-11-27")
    bars = np.memmap(WALLET/"bars.bin", "<f8","r",shape=(len(names),len(dates),7))
    return names, dates, bars


def tag(rows,dates,d,lo):
    if d.empty:
        return
    ix = dates.get_indexer(d.index)
    ok = (ix>=0)&(d.index>=lo)
    if not ok.any():
        return
    d.index += pd.Timedelta(hours=15)
    s = daily_signals(d,closed_periods(d,library().calendar,"W-FRI"))
    # Bit 0 identifies a usable range. Bits 1 and 2 split the two original
    # entry conditions. Bit 3 captures the common trend/extension prefilter.
    ready = s.eligible & s.week_up & (s.ema13>s.ema26) & (~s.extended)
    buy = s.signal.eq("buy")
    flags = ((d.high>d.low).astype("u1")+2*(buy&s.pullback).astype("u1")+
             4*(buy&s.breakout).astype("u1")+8*ready.astype("u1"))
    assert (buy == (ready & (s.pullback | s.breakout))).all()
    rows[ix[ok]]=flags.to_numpy()[ok]


def batch(bounds):
    a,b = library().panels
    dates = b.dates
    start,end=bounds
    result=np.zeros((end-start,len(dates)),dtype="u1")
    for j,sym in enumerate(list(a.ids)[start:end],start):
        rows=result[j-start]
        p=b if a.arr["flags"][j,-len(dates)]==2 else a
        valid=p.arr["volume"][j]>0
        d=pd.DataFrame({k:p.arr[k][j,valid] for k in FIELDS},index=p.dates[valid])
        tag(rows,dates,d,dates[0])
        alt=library().fallback.get(sym)
        if alt and alt.with_name("daily_none.parquet").exists():
            blocked=np.flatnonzero(p.arr["flags"][j,-len(dates):]==2)
            if len(blocked) and blocked[0]+1<len(dates):
                d=_parquet(alt)
                tag(rows,dates,d[d.volume>0].copy(),dates[blocked[0]+1])
    return start,result


def main():
    names,dates,bars=inputs()
    a,b=library().panels
    assert list(a.ids)==names==list(b.ids) and dates.equals(b.dates)
    OUT.mkdir(parents=True,exist_ok=True)
    result=np.zeros(bars.shape[:2],dtype="u1")
    with ProcessPoolExecutor(3) as pool:
        tasks=[(i,min(i+32,len(names))) for i in range(0,len(names),32)]
        for i,rows in pool.map(batch,tasks):
            result[i:i+len(rows)]=rows
            if i%1024==0:
                print(i,flush=True)
    assert np.array_equal((result&6)>0,bars[:,:,5]==1)
    print("verified buy types",np.bincount(((result&6)>>1).ravel()),flush=True)
    np.save(OUT/"triggers.npy",result)


if __name__ == "__main__":
    from app_layer.research_storage import study_command

    with study_command(OUT):
        main()
