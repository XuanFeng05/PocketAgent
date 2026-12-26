"""Point-in-time technical states and prices in trading-day order, built offline."""
import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[k]="1"
from pathlib import Path
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"plans/factor_entries"))
from factors import (np,pd,library,_parquet,FIELDS,closed_periods,daily_signals,
                     states,ema,OUT as FACT,WALLET)
from events import HORIZONS,COST

OUT=FACT.parent/"breadth_entries_20261127"
DT=np.dtype([(k,"<f8") for k in "o h l c op px gap".split()]+
            [(k,"<f4") for k in "d z vol amt atr rsi move r5 r20 r60".split()]+
            [("valid","u1"),("blocked","u1"),("flags","u1",13)])
FIRST="1997-01-01"
CUT="2011-01-04"
END="2026-11-27"


def bit(a,k):
    return (a["flags"][...,k//8] & (1<<(k%8)))!=0


def enriched(d,raw,labels):
    """Use the original warm-up and state functions, never splice two price bases."""
    r=raw.reindex(d.index)
    d=d.copy()
    d.index+=pd.Timedelta(hours=15)
    s=daily_signals(d,closed_periods(d,library().calendar,"W-FRI"))
    names,z=states(d,s)
    assert names==labels
    out=np.zeros(len(d),dtype=DT)
    c=d.close
    v=d.volume
    out["flags"]=np.packbits(z,axis=1,bitorder="little")
    out["valid"]=s.eligible
    out["o"],out["h"],out["l"],out["c"]=d.open,d.high,d.low,c
    out["op"],out["px"]=r.open,r.close
    out["gap"]=(d.open/c.shift()-1).fillna(0)
    out["move"]=c.pct_change(fill_method=None).fillna(0)
    out["d"]=c/s.ema26-1
    out["z"]=(c-s.ema26)/s.atr.replace(0,np.nan)
    out["vol"]=v/v.shift().rolling(20).mean()
    out["amt"]=(v*r.close.to_numpy()).rolling(20,min_periods=1).mean()
    out["atr"]=s.atr/c
    a=ema(c.diff().clip(lower=0),14,1/14)
    b=ema((-c.diff()).clip(lower=0),14,1/14)
    out["rsi"]=100*a/(a+b).replace(0,np.nan)
    for n in (5,20,60):
        out["r"+str(n)]=c.pct_change(n,fill_method=None)
    anchor=out["px"]/out["c"]
    good=(np.isfinite(out["op"]) & np.isfinite(out["px"]) & (out["op"]>0) &
          np.all([np.isclose(out[k]*anchor,r[name].to_numpy(),rtol=1e-4,atol=1e-6)
                  for k,name in zip("ohlc",FIELDS[:4])],axis=0))
    return out,good


@lru_cache(maxsize=1)
def previous():
    l=library()
    a,b=l.panels
    i=a.dates.searchsorted(FIRST)
    ds=a.dates[i:]
    labels=list(pd.read_csv(FACT/"labels.csv",encoding="utf-8-sig")[["family","state"]].itertuples(index=False,name=None))
    modern=np.memmap(WALLET/"bars.bin","<f8","r",shape=(len(a.ids),len(b.dates),7))
    flags=np.load(FACT/"states.npy",mmap_mode="r")
    return l,a,b,ds,labels,modern,flags


def batch(bounds):
    l,a,b,ds,labels,modern,flags=previous()
    lo,hi=bounds
    cut=ds.searchsorted(CUT)
    tile=np.zeros((hi-lo,len(ds)),dtype=DT)
    for j,sym in enumerate(list(a.ids)[lo:hi],lo):
        row=tile[j-lo]
        short=a.arr["flags"][j,-len(b.dates)]==2
        q=b if short else a
        row["blocked"][:cut]=a.arr["flags"][j,-len(ds):-len(b.dates)]==2
        row["blocked"][cut:]=q.arr["flags"][j,-len(b.dates):]==2
        def write(d,raw,start,end):
            if d.empty:return
            ix=ds.get_indexer(d.index)
            take=(ix>=start)&(ix<end)
            if not take.any():return
            vals,good=enriched(d,raw,labels)
            assert good[take].all(),(sym,"unmatched")
            row[ix[take]]=vals[take]
        raw=_parquet(l.files[sym])
        for p in ((a,b) if short else (a,)):
            v=p.arr["volume"][j]>0
            d=pd.DataFrame({k:p.arr[k][j,v] for k in FIELDS},index=p.dates[v])
            write(d,raw,cut if p is b else 0,cut if short and p is a else len(ds))
        alt=l.fallback.get(sym)
        if alt and alt.with_name("daily_none.parquet").exists():
            blocked=np.flatnonzero(row["blocked"][cut:])
            if len(blocked):
                d=_parquet(alt)
                write(d[d.volume>0],_parquet(alt.with_name("daily_none.parquet")),cut+blocked[0]+1,len(ds))
                start=cut+blocked[0]+1
                resumed=np.flatnonzero(row["px"][start:]>0)
                if len(resumed):row["blocked"][start+resumed[0]:]=0
        # The legacy feed handles post-quarantine fallback and later gaps explicitly.
        r=row[cut:]
        prior=modern[j]
        assert np.array_equal(r["valid"]>0,prior[:,5]>0),sym
        assert np.array_equal(r["flags"],flags[j]),sym
        assert np.array_equal(r["op"],prior[:,0]),sym
        assert np.array_equal(r["px"],prior[:,1]),sym
        assert np.allclose(r["gap"],prior[:,6]),sym
        assert np.array_equal(r["blocked"]>0,prior[:,5]<0),sym
    tmp=OUT/f"tile_{lo:04d}.npy"
    np.save(tmp,tile.T.copy())
    return lo,hi


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    l,a,b,ds,labels,_,_=previous()
    assert a.ids==b.ids and ds[-1]==pd.Timestamp(END)
    assert len(labels)==100 and ds[-len(b.dates):].equals(b.dates)
    meta=json.loads((WALLET/"bars.json").read_text())
    assert meta["symbols"]==list(a.ids)
    blocks=[(i,min(i+48,len(a.ids))) for i in range(0,len(a.ids),48)]
    with ProcessPoolExecutor(4) as pool:
        for k,(lo,hi) in enumerate(pool.map(batch,blocks)):
            if k%10==0:print("validated",hi,flush=True)
    arrays=[np.load(OUT/f"tile_{lo:04d}.npy",mmap_mode="r") for lo,hi in blocks]
    with (OUT/"quotes.bin").open("wb") as f:
        for start in range(0,len(ds),96):
            np.concatenate([a[start:start+96] for a in arrays],axis=1).tofile(f)
    del arrays
    for lo,hi in blocks:
        (OUT/f"tile_{lo:04d}.npy").unlink()
    info=dict(symbols=list(a.ids),dates=ds.strftime("%Y-%m-%d").tolist(),
              states=labels,record=DT.itemsize,verified_modern=len(a.ids)*len(b.dates))
    (OUT/"info.json").write_text(json.dumps(info,ensure_ascii=False),encoding="utf8")
    print("archive",len(ds),len(a.ids),DT.itemsize)


class Market:
    def __init__(self):
        info=json.loads((OUT/"info.json").read_text(encoding="utf8"))
        self.names=np.array(info["symbols"])
        self.dates=pd.DatetimeIndex(pd.to_datetime(info["dates"]))
        self.days=np.array(info["dates"])
        assert info["record"]==DT.itemsize
        self.bar=np.memmap(OUT/"quotes.bin",dtype=DT,mode="r",shape=(len(self.dates),len(self.names)))
        self.star=np.char.startswith(self.names,"688")|np.char.startswith(self.names,"689")
        self.gem=np.char.startswith(self.names,"3")
        self.board=self.star.astype(int)*2+self.gem
        self.cut=self.index(CUT)
        self.end=len(self.dates)
    def index(self,d):
        return int(self.dates.searchsorted(d))


if __name__=="__main__":
    main()
