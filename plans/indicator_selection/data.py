"""Read local market sources, verify their identity and prepare causal selection inputs."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"all_ashare"))
from monthly import DATA, J, R, loadpan, sha

OUT=J/"indicator_selection"
OUT.mkdir(exist_ok=True)
RULES=("long_ma","dual_ma","macd","short_ma","boll","kdj")
STOPS=np.array([.10,0,.05,.05,.10,.05])


def dump(path, value):
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8")


def calendar(dates):
    full=pd.read_parquet(R/"runtime_layer/data/market_parts/_global/trade_calendar.parquet")
    sessions=pd.DatetimeIndex(full.loc[full.is_trading_day,"date"]).as_unit("ns")
    at=sessions.get_indexer(dates)
    assert (at>=0).all() and at[-1]+1<len(sessions)
    return dates.to_period("Q")!=sessions[at+1].to_period("Q")


def build():
    sy,dates,p=loadpan("all")
    manifest=pd.read_csv(J/"universe.csv")
    assert list(sy)==manifest.symbol.tolist()
    with (OUT/"calendar.txt").open("w") as f:
        for day,is_end in zip(dates,calendar(dates)):
            print(day.date(),int(is_end),file=f)
    amount=np.lib.format.open_memmap(OUT/"amount.npy",mode="w+",shape=(len(sy),len(dates)),dtype="float64")
    raw_open=np.lib.format.open_memmap(OUT/"raw_open.npy",mode="w+",shape=amount.shape,dtype="float64")
    amount[:]=np.nan;raw_open[:]=np.nan
    for i,r in enumerate(manifest.itertuples()):
        file=DATA/r.source
        if sha(file)!=r.file_sha256:raise ValueError(f"Source changed: {r.symbol}")
        frame=pd.read_parquet(file,columns=["datetime","open","amount"])
        ix=dates.get_indexer(pd.to_datetime(frame.datetime));valid=ix>=0
        amount[i,ix[valid]]=frame.amount.to_numpy()[valid];raw_open[i,ix[valid]]=frame.open.to_numpy()[valid]
    amount.flush();raw_open.flush()
    idx=next((DATA/"market_parts").glob("bucket=*/000300_SH/daily_none.parquet"))
    bench=pd.read_parquet(idx).set_index("datetime").sort_index().reindex(dates)
    assert bench.close.notna().all()
    bench[["open","close"]].to_parquet(OUT/"index.parquet")
    hashes={str(pth.relative_to(J)):sha(pth) for pth in [J/"universe.csv",J/"all"/"bars.bin",J/"all"/"calendar.txt",J/"all"/"names.txt",J/"all"/"index.json",*(J/"all").glob("*.npy")]}
    previous=json.loads((J/"low_frequency_extension"/"inputs.json").read_text(encoding="utf-8"))["hashes"]
    for name,digest in hashes.items():
        if name in previous: assert digest==previous[name],name
    dump(OUT/"manifest.json",dict(stock_files=len(sy),sessions=len(dates),hashes=hashes,index_sha256=sha(idx),
                                protocol_sha256=sha(HERE/"PROTOCOL.md")))
    print("verified raw sources",len(sy),"sessions",len(dates),flush=True)


if __name__=="__main__":build()
