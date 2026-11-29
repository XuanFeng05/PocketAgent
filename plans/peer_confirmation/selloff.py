"""Downside group shocks and a same-date randomized allocation."""
from concurrent.futures import ThreadPoolExecutor
import subprocess
import sys

import numpy as np
import pandas as pd
from peer_data import BASE,HERE,OUT,PREVIOUS,PERIODS,R,load,features,group_returns,sources,summarize,dump
from run_peer import ceiling


def prepare():
    sy,ds,p=load(BASE/"lifetime")
    climate=pd.read_csv(BASE/"lifetime/market.txt",sep=" ")
    mr=climate.ew_return.to_numpy();wash=climate.wash.to_numpy(bool)
    daily,five,_,_=features(p,mr);groups=np.load(OUT/"groups.npz")
    originals=np.zeros(daily.shape,np.uint16);matched=np.zeros_like(originals)
    quarters=ds.to_period("Q");starts=np.flatnonzero(np.r_[True,quarters[1:]!=quarters[:-1]])
    sessions=ds.strftime("%m-%d").to_numpy()
    normal=~(((sessions>="01-15")&(sessions<="03-15"))|((sessions>="09-20")&(sessions<="10-20")))
    counts=np.zeros(4,int)
    for a,b in zip(starts,np.r_[starts[1:],len(ds)]):
        for rand in (False,True):
            peers=groups[str(quarters[a].ordinal)+("r" if rand else "p")]
            last=np.full(len(sy),-1000);slow=last.copy()
            for left in range(a,b,16):
                right=min(left+16,b);sl=slice(left,right)
                previous=np.maximum(0,np.arange(left,right)-1)
                valid=(p["volume"][:,sl]>0)&(p["volume"][:,previous]>0)&(np.arange(left,right)>0)
                raw=np.where(valid,p["close"][:,sl]/p["close"][:,previous]-1,np.nan)
                rel=(1+raw)/(1+mr[sl])-1;rf=five[:,sl]
                neg,frac=group_returns(-raw,peers)
                rel_med,_=group_returns(-rel,peers)
                medium,frac20=group_returns(-rf,peers)
                _,pos=group_returns(raw,peers)
                for k,t in enumerate(range(left,right)):
                    if not normal[t]:
                        last.fill(-1000);slow.fill(-1000);continue
                    if wash[t]:continue
                    r=raw[:,k];valid=np.isfinite(r)
                    absolute=valid&(neg[:,k]>=.03)&(frac[:,k]>=.8)
                    shock=absolute&(rel_med[:,k]>=.02)
                    slowshock=(rf[:,k]<=-.04)&(medium[:,k]>=.06)&(frac20[:,k]>=.8)
                    rises=valid&(r>0)&(neg[:,k]<0)&(pos[:,k]>=.6)
                    confirm=(t-last<=3)&rises;sc=(t-slow<=3)&rises
                    last[confirm]=-1000;slow[sc]=-1000
                    last[shock]=t;slow[slowshock]=t
                    if rand:
                        for bit,test in [(8,shock),(9,confirm),(10,slowshock)]:
                            originals[:,t]|=test.astype(np.uint16)<<bit
                    else:
                        eligible=valid&np.isfinite(neg[:,k])
                        own_conditions=(eligible,eligible&(r<=-.02),eligible&(r>=-neg[:,k]+.02),eligible&(r>0))
                        tests=(shock,shock&(r<=-.02),shock&(r>=-neg[:,k]+.02),confirm,
                               shock&(neg[:,k]>=.05),absolute,slowshock,sc)
                        for bit,test in enumerate(tests):
                            originals[:,t]|=test.astype(np.uint16)<<bit
                            if bit<4:
                                n=int(test.sum())
                                if n:
                                    pool=np.flatnonzero(own_conditions[bit]);assert len(pool)>=n
                                    rng=np.random.default_rng([69077,bit,t])
                                    ix=rng.choice(pool,n,replace=False)
                                    matched[ix,t]|=1<<bit;counts[bit]+=n
        if ds[a].quarter==1 and ds[a].year%10==0:print(ds[a].year,flush=True)
    for label,tape in (("sale",originals),("sale_matched",matched)):
        np.save(OUT/f"{label}.npy",tape)
        for stage in ("main","old","reserved","lifetime"):
            f,_,clock=sources(stage)
            ix=pd.Index(sy).get_indexer((f/"names.txt").read_text().split())
            ts=ds.get_indexer(pd.to_datetime(pd.read_csv(OUT/f"days_{clock}.txt",sep=" ").date))
            assert min(ix.min(),ts.min())>=0
            with (OUT/f"{label}_{clock}.bin").open("wb") as stream:
                for k in range(0,len(ts),64):np.ascontiguousarray(tape[np.ix_(ix,ts[k:k+64])].T,dtype="<u2").tofile(stream)
    dump(HERE/"selloff_raw_counts.json",dict(zip(("shock","drop","resilient","recover"),map(int,counts))))


def run(stage,tag,a,b,years,label="sale",quick=False,exclude="none"):
    f,mkt,clock=sources(stage);prefix=label+"_"+tag
    path=OUT/f"{prefix}.csv";events=OUT/f"trades_{prefix}.csv"
    subprocess.run([str(R/"runtime_layer/tmp/peer_book.exe"),str(f),str(mkt/"market.txt"),str(OUT/f"days_{clock}.txt"),
                    str(OUT/f"{label}_{clock}.bin"),a,b,str(path),str(events),exclude,"sale_primary" if quick else "sale"],check=True)
    d=pd.read_csv(path,low_memory=False);d.to_parquet(OUT/f"{prefix}.parquet",index=False)
    ref=pd.read_parquet(OUT/f"{stage}.parquet",filters=[("account","==","base")])
    if tag==stage:
        z=d[d.account=="base"].set_index(["symbol","mode"]).sort_index()
        v=ref[ref["mode"].isin(d["mode"].unique())].set_index(["symbol","mode"]).sort_index()
        for field in ("nav","mdd","buys"):np.testing.assert_allclose(v[field],z[field],rtol=1e-10,atol=1e-10)
    return summarize(d,tag,years,b,stage=="lifetime"),ceiling(pd.read_csv(events),d,tag,b,years)


def main():
    if "--prepare" in sys.argv:prepare();return
    if "--annual" in sys.argv:
        def annual(y):
            stage=next(k for k,(a,b,_) in PERIODS.items() if k!="lifetime" and int(a)<=y<=int(b[:4]))
            rows,_=run(stage,str(y),str(y),min(f"{y}-12-31",PERIODS[stage][1]),None,quick=True)
            return [r for r in rows if r["sample"]=="inception"]
        with ThreadPoolExecutor(max_workers=2) as pool:rows=[r for g in pool.map(annual,range(1997,2027)) for r in g]
        pd.DataFrame(rows).to_csv(HERE/"sale_years.csv",index=False,encoding="utf-8-sig");return
    label="sale_matched" if "--matched" in sys.argv else "sale"
    def one(stage):return run(stage,stage,*PERIODS[stage],label=label,quick=label!="sale")
    with ThreadPoolExecutor(max_workers=2) as pool:groups=list(pool.map(one,["main","early","old","reserved","extension","lifetime"]))
    pd.DataFrame([r for g,_ in groups for r in g]).to_csv(HERE/f"{label}_results.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame([r for _,o in groups for r in o]).to_csv(HERE/f"{label}_ceiling.csv",index=False,encoding="utf-8-sig")
    if label=="sale":
        rows,_=run("main","without_2024","2022","2025-12-31",4,quick=True,exclude="2024")
        pd.DataFrame(rows).to_csv(HERE/"sale_without_2024.csv",index=False,encoding="utf-8-sig")


if __name__=="__main__":main()
