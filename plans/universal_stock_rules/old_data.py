"""Reconstruct the reserved 2000–2013 historical panel from verified local files."""
import numpy as np
import pandas as pd
from market import J,R,OUT,make,dump,sha
from data import DATA
HIST=OUT/"historical"
HIST.mkdir(exist_ok=True)


def load(folder=HIST):
    sy=np.array((folder/"names.txt").read_text().split());dates=pd.DatetimeIndex(pd.to_datetime((folder/"calendar.txt").read_text().split()))
    p={k:np.load(folder/(k+".npy"),mmap_mode="r") for k in ["open","high","low","close","volume","flags"]}
    return sy,dates,p


def main(folder=HIST,start="2000",end="2014",dates=None):
    folder.mkdir(exist_ok=True)
    manifest=pd.read_csv(J/"universe.csv");u=manifest[manifest["first"]<end].reset_index(drop=True)
    cal=pd.read_parquet(R/"runtime_layer/data/market_parts/_global/trade_calendar.parquet")
    if dates is None:dates=pd.DatetimeIndex(cal.loc[cal.is_trading_day,"date"]).as_unit("ns")
    dates=dates[(dates>=start)&(dates<end)]
    p={}
    for k in ["open","high","low","close","volume","flags"]:
        p[k]=np.lib.format.open_memmap(folder/(k+".npy"),mode="w+",shape=(len(u),len(dates)),dtype="uint8" if k=="flags" else "float64")
        p[k][:]=0 if k=="flags" else np.nan
    action=pd.read_parquet(J/"market_actions.parquet")
    action=action[action.category.isin([1,11,12,13,14,15])&(action.date>=int(start)*10000+101)&(action.date<int(end)*10000+101)]
    groups=dict(tuple(action.groupby("symbol")));count=blocked=0
    for j,row in enumerate(u.itertuples()):
        path=DATA/row.source
        assert sha(path)==row.file_sha256
        f=pd.read_parquet(path,columns=["datetime","open","high","low","close","volume"]).sort_values("datetime")
        f=f[f.datetime<end]
        if f.empty:continue
        day=pd.DatetimeIndex(f.datetime);dt=day.strftime("%Y%m%d").to_numpy(dtype=int);close=f.close.to_numpy()
        step=np.ones(len(f));cut=99999999
        for e in groups.get(row.symbol,action.iloc[:0]).sort_values("date").itertuples():
            off=dt.searchsorted(e.date)
            if not 0<off<len(dt):continue
            if e.category!=1:cut=min(cut,e.date);continue
            adj=(close[off-1]-e.cash/10+e.rights*e.rights_price/10)/(close[off-1]*(1+(e.bonus+e.rights)/10))
            if not np.isfinite(adj) or adj<=0 or min(e.bonus,e.cash,e.rights,e.rights_price)<0:cut=min(cut,e.date);continue
            step[off]*=adj;count+=1
        factor=np.r_[np.cumprod(step[:0:-1])[::-1],1.];ix=dates.get_indexer(day);keep=(ix>=0)&(dt<cut)
        for k in ["open","high","low","close","volume"]:
            values=f[k].to_numpy()
            if k!="volume":values=values*factor
            p[k][j,ix[keep]]=values[keep]
        p["flags"][j,ix[keep]]=1
        if cut<99999999:
            p["flags"][j,dates.searchsorted(pd.Timestamp(str(cut))):]=2;blocked+=1
    for value in p.values():value.flush()
    (folder/"names.txt").write_text("\n".join(u.symbol)+"\n");(folder/"calendar.txt").write_text("\n".join(dates.strftime("%Y-%m-%d"))+"\n")
    with (folder/"bars.bin").open("wb") as stream:
        for t in range(0,len(dates),32):
            v=np.array(p["volume"][:,t:t+32].T);v[p["flags"][:,t:t+32].T==2]=-2.
            np.stack([p[k][:,t:t+32].T for k in ["open","high","low","close"]]+[v],axis=-1).astype("<f8",copy=False).tofile(stream)
    make(u.symbol.to_numpy(),dates,p,folder/"market.txt")
    dump(folder/"inputs.json",dict(codes=len(u),sessions=len(dates),actions=count,special_quarantines=blocked,
                                  source_manifest_sha256=sha(J/"universe.csv"),wire_sha256=sha(folder/"bars.bin")))
    print("older archive rebuilt",len(u),len(dates),count,blocked,flush=True)


if __name__=="__main__":main()
