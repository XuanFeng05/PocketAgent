"""Compare crowding out, fixed sleeves and a medium-term market regime with matched event windows."""
from concurrent.futures import ThreadPoolExecutor
import sys
import numpy as np
import pandas as pd
from reaction import condition
from study_policy import HERE,OUT,PERIODS,REPS,inputs,schedule,replay,summarize


def breakouts(start,core,m):
    index=core["index"]
    in_window=np.zeros(len(core),bool)
    for i in start:in_window[i:i+63]=True
    clocks={}
    for name,h,weak,zone in [("break20",20,False,"in"),("break60",60,False,"in"),("weak20",20,True,"in"),
                             ("outside",20,False,"out"),("anytime",20,False,"all")]:
        raw=((index>index.shift(1).rolling(h).max()) & ((m.breadth<.6) if weak else (m.breadth>=.6))).to_numpy()
        if zone!="all":raw&=in_window if zone=="in" else ~in_window
        signal=np.zeros(len(core),bool);last=-100
        for day in np.flatnonzero(raw):
            if day-last>10 and day+1<len(core):signal[day+1]=True;last=day
        clocks[name]=signal
    return clocks


def prepare():
    ds,m,core=inputs();o=pd.read_csv(HERE/"trade_dates.csv");idx=ds.get_indexer(pd.to_datetime(o.entry))
    raw,_=condition(ds,idx,m);now=np.zeros(len(ds),bool);now[idx]=True
    s=np.zeros(len(ds),np.uint64);planned=core.nat_pre_both.gt(0).to_numpy()
    for bit,allowed in [(0,now),(1,(raw&2)>0)]:
        for t in np.flatnonzero(allowed):
            s[t]|=np.uint64(1<<bit)
            if not planned[t:t+11].any():s[t]|=np.uint64(1<<(2+bit))
            md=ds[t].strftime("%m-%d")
            if not ("01-15"<=md<="03-15" or "09-15"<=md<="10-15"):s[t]|=np.uint64(1<<(4+bit))
    clocks=breakouts(idx,core,m)
    for bit,signal in enumerate(clocks.values(),start=6):s[signal]|=np.uint64(1<<bit)
    s[:-1]|=planned[1:].astype(np.uint64)<<np.uint64(63)
    schedule(core,s,"funding")
    d=pd.DataFrame(clocks,index=ds);d=d.loc["2008-03-01":"2025-12-31"]
    d.groupby(d.index.year).sum().to_csv(HERE/"regime_signal_counts.csv",encoding="utf-8-sig")
    matched=pd.read_csv(OUT/"matched_dates.csv")
    tape=np.zeros(len(ds),np.uint64)
    for seed,g in matched.groupby("seed"):
        cl=breakouts(ds.get_indexer(pd.to_datetime(g.control)),core,m)
        tape|=cl["break20"].astype(np.uint64)<<np.uint64(seed)
    schedule(core,tape,"breakout_null")


def run(job):
    tag,null=job;a,b=PERIODS[tag];name="breakout_null" if null else "funding"
    d=replay(a,b,name+"_"+tag,name,REPS if null else 0,option="batch" if null else "funding")
    if not null:
        old=pd.read_parquet(OUT/f"actual_{tag}.parquet",filters=[("rule","==","announce10"),("account","==","plus50")]).set_index(["symbol","mode"]).sort_index()
        ref=d[(d.rule=="announce")&(d.account=="shared50")].set_index(old.index.names).sort_index()
        for f in ("nav","mdd","buys","sells"):np.testing.assert_allclose(old[f],ref[f],rtol=1e-10,atol=1e-10)
    return summarize(d,tag,a,b)


def main():
    null="--null" in sys.argv
    if not null:prepare()
    with ThreadPoolExecutor(max_workers=2) as pool:rows=[r for batch in pool.map(run,[(k,null) for k in PERIODS]) for r in batch]
    pd.DataFrame(rows).to_csv(HERE/("breakout_placebo.csv" if null else "funding_results.csv"),index=False,encoding="utf-8-sig")


if __name__=="__main__":main()
