"""Build close-time shock signals from the point-in-time quote history."""
from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"staged_recovery"))
from study_stage import R,BASE,OUT as STAGED,PRIOR,PREVIOUS,J,PERIODS,sources,lifetime_cagr,sha,dump
from old_data import load
from market_recovery import calendar_mask

OUT=BASE/"price_shocks";OUT.mkdir(exist_ok=True)
FEATURES=("volume_close","any_close","quiet_close","failed","breakout","relative","limit_proxy","one_price")
SEEDS=8


def limit_ratio(name,dates):
    if name.startswith("688"):return np.full(len(dates),1.20)
    if name.startswith(("300","301","302")):return np.where(dates>=pd.Timestamp("2020-08-24"),1.20,1.10)
    return np.full(len(dates),1.10)


def one(name,dates,prices,j,raw_open,ew):
    ix=np.flatnonzero(prices["volume"][j]>0);out=np.zeros(len(dates),np.uint32)
    groups=np.full(len(dates),-1,np.int8);rank=np.full(len(dates),np.nan,np.float32)
    if len(ix)<101:return out,groups,rank
    c=prices["close"][j,ix];o=prices["open"][j,ix];hi=prices["high"][j,ix];lo=prices["low"][j,ix]
    vol=prices["volume"][j,ix]
    vm=pd.Series(vol).rolling(20).median().shift().to_numpy()
    ph=pd.Series(hi).rolling(60).max().shift().to_numpy()
    previous=np.r_[np.nan,c[:-1]];rr=c/previous-1
    sigma=pd.Series(rr).rolling(20).std().shift().to_numpy()
    consecutive=np.r_[False,np.diff(ix)==1]&(np.arange(len(ix))>=100)
    normal=calendar_mask(dates)
    eligible=consecutive&normal[ix]
    move=eligible&(rr>=.07-1e-10)
    spread=hi-lo;flat=spread<1e-10*np.maximum(hi,1.)
    top=move&~flat&(c>=hi-.10*spread-1e-11);active=top&(vol>=1.5*vm)
    cents=np.rint(100*raw_open[ix,j]*c/o).astype(np.int64)
    prior_cents=np.r_[0,cents[:-1]];mult=limit_ratio(name,dates[ix]);pct=np.rint(100*mult).astype(int)
    target=(prior_cents*pct+50)//100
    unit=raw_open[ix,j]/o
    no_change=np.r_[False,np.isclose(unit[1:],unit[:-1],atol=1e-7,rtol=1e-6)]
    proxy=eligible&no_change&(cents==target)&(dates[ix]>=pd.Timestamp("1996-12-16"))
    feats=(active,top,top&(vol<=vm),eligible&(hi/previous>=1.07-1e-10)&~flat&(c<=lo+.5*spread)&(c<=.97*hi),
           active&(c>ph*(1+1e-10)),active&(rr-ew[ix]>=.05-1e-10),proxy&~flat,move&flat)
    for bit,f in enumerate(feats):out[ix]|=f.astype(np.uint32)<<bit
    pool=move&~flat
    groups[ix[pool]]=np.searchsorted([.095,.105,.15],rr[pool]).astype(np.int8)
    rank[ix[pool]]=sigma[pool]
    return out,groups,rank


def main():
    names,ds,p=load(BASE/"lifetime")
    raw=np.memmap(PREVIOUS/"raw_lifetime.bin",mode="r",dtype="<f8",shape=(len(ds),len(names)))
    ew=pd.read_csv(BASE/"lifetime/market.txt",sep=" ").ew_return.to_numpy()
    shape=(len(names),len(ds))
    bits=np.lib.format.open_memmap(OUT/"bits.npy",mode="w+",dtype="<u4",shape=shape)
    pool=np.full(shape,-1,np.int8);vol=np.full(shape,np.nan,np.float32)
    for j,name in enumerate(names):bits[j],pool[j],vol[j]=one(name,ds,p,j,raw,ew)
    raw_count=0;same=np.zeros(SEEDS,int)
    for t in range(len(ds)):
        hit=(bits[:,t]&1)!=0
        if not hit.any():continue
        raw_count+=hit.sum()
        for bucket in range(4):
            members=np.flatnonzero(pool[:,t]==bucket)
            members=members[np.lexsort((members,vol[members,t]))]
            for q,g in enumerate(np.array_split(members,3)):
                n=hit[g].sum()
                if not n:continue
                for seed in range(SEEDS):
                    rng=np.random.default_rng([81497,seed,t,bucket,q])
                    sample=rng.choice(g,int(n),replace=False)
                    bits[sample,t]|=np.uint32(1)<<(8+seed)
                    same[seed]+=hit[sample].sum()
    bits.flush()
    counts=[]
    for year in sorted(set(ds.year)):
        x=bits[:,ds.year==year]
        for i,key in enumerate(FEATURES):
            counts.append(dict(year=year,indicator=key,signals=int(np.count_nonzero(x&(1<<i))),dates=int(np.any(x&(1<<i),axis=0).sum())))
    pd.DataFrame(counts).to_csv(HERE/"signal_counts.csv",index=False,encoding="utf-8-sig")
    for stage in ("main","old","reserved","lifetime"):
        folder,_,clock=sources(stage);sy=(folder/"names.txt").read_text().split()
        dates=pd.to_datetime(pd.read_csv(PRIOR/f"failure_{clock}.txt",sep=" ").date)
        rows=pd.Index(names).get_indexer(sy);cols=ds.get_indexer(dates)
        assert min(rows.min(),cols.min())>=0
        with (OUT/f"bits_{clock}.bin").open("wb") as f:
            for a in range(0,len(cols),64):np.ascontiguousarray(bits[np.ix_(rows,cols[a:a+64])].T,dtype="<u4").tofile(f)
    dump(HERE/"randomization.json",dict(seeds=SEEDS,raw_signal_count=int(raw_count),shared_real_and_random=same.tolist()))
    print("Signals:",raw_count,flush=True)


if __name__=="__main__":main()
