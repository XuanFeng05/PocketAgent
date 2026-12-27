"""Recompute all previous technical states on time-forward reciprocal OHLCV candles."""
from core import data, np, pd, OUT, INV, LABELS, summary, bit
from archive import previous, _parquet, FIELDS, daily_signals, closed_periods, states
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time, os, sys


def invert(d):
    """High maps to 1/low and low to 1/high. Same dates, same share volume."""
    x=d.copy()
    x["open"]=1./d.open
    x["close"]=1./d.close
    x["high"]=1./d.low
    x["low"]=1./d.high
    return x


def encode(d,calendar):
    if d.empty:return np.empty(0,dtype=INV)
    assert (d[["open","high","low","close"]]>0).all().all()
    x=invert(d)
    assert x.index.equals(d.index) and np.array_equal(x.volume,d.volume)
    assert np.all(x.high>=x.low)
    x.index+=pd.Timedelta(hours=15)
    calc=daily_signals(x, closed_periods(x,calendar,"W-FRI"))
    labels, f=states(x,calc)
    assert [(a,b) for a,b in LABELS]==labels
    out=np.zeros(len(x),dtype=INV)
    out["d"]=x.close/calc.ema26-1.
    out["z"]=(x.close-calc.ema26)/calc.atr.replace(0,np.nan)
    out["flags"]=np.packbits(f,axis=1,bitorder="little")
    out["valid"]=calc.eligible
    return out


def tile(pair):
    lo,hi=pair
    dest=OUT/"mirror_tiles"/f"tile_{lo:04d}.npy"
    book,full,modern,ds,_,prior,_=previous()
    cut=len(ds)-len(modern.dates)
    values=np.zeros((hi-lo,len(ds)),dtype=INV)
    def append(bars,start,end):
        ids=ds.get_indexer(bars.index)
        pick=(ids>=start)&(ids<end)
        if pick.any():
            rec=encode(bars,book.calendar)
            row[ids[pick]]=rec[pick]
    for j,code in enumerate(list(full.ids)[lo:hi],lo):
        row=values[j-lo]
        short=full.arr["flags"][j,-len(modern.dates)]==2
        for panel in ([full,modern] if short else [full]):
            v=panel.arr["volume"][j]>0
            frame=pd.DataFrame({key:panel.arr[key][j,v] for key in FIELDS},index=panel.dates[v])
            append(frame,cut if panel is modern else 0,cut if short and panel is full else len(ds))
        alt=book.fallback.get(code)
        if alt and alt.with_name("daily_none.parquet").exists():
            bad=np.flatnonzero(prior[j,:,5]<0)
            if len(bad):
                d=_parquet(alt)
                append(d[d.volume>0],cut+int(bad[0])+1,len(ds))
        if not np.array_equal(row["valid"][cut:]>0,prior[j,:,5]>0):
            raise ValueError(f"Eligibility changed after inversion: {code}")
    np.save(dest,values.T.copy())
    return lo,hi


def verify(m,inv):
    n=0
    ties=[]
    overlap={k:0 for k in ["linear","reciprocal","intersection","atr_linear","atr_reciprocal"]}
    for i in range(0,m.end,48):
        x=inv[i:i+48]
        a=m.bar[i:i+48]
        assert np.array_equal(x["valid"],a["valid"])
        v=a["valid"]>0
        assert np.isfinite(x["d"][v]).all() and np.isfinite(x["z"][v]).all()
        n+=int(v.sum())
        # A strict inequality between adjacent floats may collapse to equality
        # after rounding a reciprocal. Audit each such switch with actual bars.
        for p,q in ((95,96),(96,95),(97,98),(98,97),(86,86),(87,87),(84,85),(85,84)):
            old=bit(a,p)
            new=bit(x,q)
            if np.array_equal(old,new):continue
            assert p not in (86,87)
            runs={95:3,96:3,97:5,98:5,84:1,85:1}[p]
            for u,s in zip(*np.where(old!=new)):
                t=i+u
                assert old[u,s] and not new[u,s]
                hist=m.bar[:t+1,s]["c"]
                prices=hist[hist>0][-runs-1:]
                steps=np.diff(prices)
                inverse_steps=np.diff(1./prices)
                assert len(steps)==runs and np.all(steps*(1 if p in (95,97,84) else -1)>0)
                same=inverse_steps==0
                assert same.any() and np.all(np.abs(steps[same]/prices[:-1][same])<1.e-14)
                ties.append((m.days[t],m.names[s],p,q,float(np.abs(steps[same]/prices[:-1][same]).max())))
        up=bit(a,21); down=bit(x,22)
        for k,flag in zip(overlap,(up,down,up&down,bit(a,29),bit(x,30))):
            overlap[k]+=int(flag.sum())
    pd.DataFrame(ties,columns=["date","symbol","original","inverse","diff"]).to_csv(
        OUT/"float_ties.csv",index=False)
    return dict(verified=True,days=m.end,stocks=len(m.names),valid=n,precision_ties=len(ties),**overlap)


def main(workers=2,resume=False):
    m=data()
    folder=OUT/"mirror_tiles"
    folder.mkdir(parents=True,exist_ok=True)
    summary("inv_check",dict(verified=False))
    bounds=[(j,min(j+80,len(m.names))) for j in range(0,len(m.names),80)]
    pending=list(bounds)
    if resume:
        def usable(pair):
            lo,hi=pair
            try:
                z=np.load(folder/f"tile_{lo:04d}.npy",mmap_mode="r")
                return z.shape==(m.end,hi-lo) and z.dtype==INV
            except (ValueError,FileNotFoundError,OSError):
                return False
        pending=[pair for pair in bounds if not usable(pair)]
    t0=time.monotonic()
    print("Reciprocal candles",len(pending),"/",len(bounds),"tiles",flush=True)
    if pending:
        with ProcessPoolExecutor(workers) as pool:
            for k,(lo,hi) in enumerate(pool.map(tile,pending),1):
                if k%4==0 or k in (1,len(pending)):
                    print("recomputed",k,len(pending),hi,round(time.monotonic()-t0,1),flush=True)
    pieces=[np.load(folder/f"tile_{lo:04d}.npy",mmap_mode="r") for lo,_ in bounds]
    stage=np.lib.format.open_memmap(OUT/"inverse.npy",mode="w+",dtype=INV,shape=m.bar.shape)
    for i in range(0,m.end,80):
        stage[i:i+80]=np.concatenate([x[i:i+80] for x in pieces],axis=1)
    stage.flush()
    final=verify(m,stage)
    summary("inv_check",final)
    print(final,flush=True)


if __name__=="__main__":
    if "--check" in sys.argv:
        check=verify(data(),np.load(OUT/"inverse.npy",mmap_mode="r"))
        summary("inv_check",check)
        print(check,flush=True)
    else:
        main(resume="--resume" in sys.argv)
