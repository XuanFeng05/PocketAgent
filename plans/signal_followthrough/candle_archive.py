"""Rebuild local OHLC and volume for all the stock windows used by the offline viewer."""
import sys,time
from pathlib import Path
import numpy as np
import pandas as pd
from frozen import Tape,OUT,VALID,BLOCK,JUMP
from after_exit import raw_map,rawread,BEFORE,AFTER

# One row per (symbol,market session). Prices are contemporaneous raw cents;
# consumers scale the entire OHLC vector by the same reviewed close factor.
# Volume is stored whole in shares. Empty days are not rendered as zero prices.
PACK=np.dtype([("o","<u4"),("h","<u4"),("l","<u4"),("c","<u4"),
               ("ema","<u4"),("flags","<u4"),("volume","<f8")])
assert PACK.itemsize==32


def indices(trades,size):
    spans=np.zeros(size+1,np.int32)
    left=np.maximum(0,trades.entry.to_numpy(int)-BEFORE)
    right=np.minimum(size,np.maximum(trades.entry.to_numpy(int)+60,trades.mark.to_numpy(int)+1+AFTER))
    np.add.at(spans,left,1)
    np.add.at(spans,right,-1)
    return np.flatnonzero(spans[:-1].cumsum()>0)


def bars_for_symbol(tape,sid,days,raw,dt):
    rec=np.zeros(len(days),PACK)
    q=tape.bars[sid];flags=q["flag"][days]
    valid=(flags&VALID)>0
    rec["flags"]=flags
    align=raw.reindex(dt[days])
    prices=align[["open","high","low","close"]].to_numpy(float)
    vol=align.volume.to_numpy(float)
    good=np.isfinite(prices).all(axis=1)&(prices>0).all(axis=1)&np.isfinite(vol)&(vol>0)
    good&=(prices[:,1]>=prices.max(axis=1)-.000001)&(prices[:,2]<=prices.min(axis=1)+.000001)
    # Cross-check the two adjusted prices that are already on the simulation tape.
    ratio=prices[:,0]/prices[:,3]
    observed=np.divide(q["op"][days],q["cl"][days],out=np.zeros(len(days)),where=valid)
    use=valid&good&np.isclose(ratio,observed,atol=1.e-5,rtol=1.e-4)
    for j,k in enumerate(("o","h","l","c")):
        rec[k][use]=np.rint(prices[use,j]*100).astype(np.uint32)
    rec["volume"][use]=vol[use]
    # EMA26 uses past quoted prices only and restarts on an adjustment barrier.
    observed=(q["flag"]&VALID)>0
    blocked=(q["flag"]&BLOCK)>0
    ema=np.full(len(q),np.nan);start=0
    for stop in np.r_[np.flatnonzero(blocked&~np.r_[blocked[1:],False])+1,len(q)]:
        if start<stop:
            clean=np.where(observed[start:stop],q["cl"][start:stop],np.nan)
            ema[start:stop]=pd.Series(clean).ewm(span=26,adjust=False,ignore_na=True,min_periods=26).mean()
        start=stop
    value=ema[days[use]]/q["cl"][days[use]]*prices[use,3]
    rec["ema"][use]=np.nan_to_num(value*10000).round().astype(np.uint32)
    return rec,int((valid&~use).sum())


def build():
    from bundle_data import KEYS
    tape=Tape()
    d=pd.read_parquet(OUT/"risk_details.parquet",filters=[("key","in",KEYS)],columns=["s","entry","mark"])
    file=raw_map()
    dt=pd.DatetimeIndex(tape.days)
    start=time.monotonic()
    offset=0;log=[]
    with (OUT/"candles.bin").open("wb") as dst:
        for n,(sid,g) in enumerate(d.groupby("s"),1):
            symbol=tape.symbols.symbol.iat[sid]
            ids=indices(g,len(dt))
            quotes=rawread(file[symbol])
            rec,unmatched=bars_for_symbol(tape,sid,ids,quotes,dt)
            rec.tofile(dst)
            log.append((sid,symbol,offset,len(ids),int((rec["c"]>0).sum()),unmatched))
            offset+=len(ids)
            if n%750==0:print(n,offset,"seconds",round(time.monotonic()-start,1),flush=True)
    meta=pd.DataFrame(log,columns=["s","symbol","offset","n","quoted","mismatch"])
    meta.to_csv(OUT/"candle_index.csv",index=False)
    print("complete",len(meta),meta[["n","quoted","mismatch"]].sum().to_dict(),flush=True)


class Archive:
    def __init__(self):
        self.index=pd.read_csv(OUT/"candle_index.csv").set_index("s")
        self.data=np.memmap(OUT/"candles.bin",dtype=PACK,mode="r")
        assert len(self.data)==self.index.n.sum()
    def fetch(self,sid,g,total):
        info=self.index.loc[sid]
        ids=indices(g,total)
        assert len(ids)==int(info.n)
        start=int(info.offset)
        return ids,self.data[start:start+len(ids)]


if __name__=="__main__":build()
