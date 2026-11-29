from concurrent.futures import ThreadPoolExecutor
import subprocess
import sys

import numpy as np
import pandas as pd
from peer_data import HERE,OUT,BASE,PREVIOUS,PERIODS,R,J,load,sources,dump
from study import lifetime_cagr


def prepare():
    names,ds,p=load(BASE/"lifetime");groups=np.load(OUT/"groups.npz")
    actual_days=set();maps={}
    for stage in ("main","old","reserved","lifetime"):
        f,market,clock=sources(stage)
        m=pd.read_csv(market/"market.txt",sep=" ")
        orders=pd.read_csv(OUT/f"days_{clock}.txt",sep=" ")
        assert m.date.equals(orders.date)
        select=orders.nat_pre_both.gt(0)|m.wash.shift(1,fill_value=0).eq(1)
        actual_days.update(m.date[select].tolist())
        ix=pd.Index(names).get_indexer((f/"names.txt").read_text().split())
        ts=ds.get_indexer(pd.to_datetime(m.date));assert min(ix.min(),ts.min())>=0
        maps[clock]=(ix,ts)
    t=ds.get_indexer(pd.to_datetime(sorted(actual_days)));t=t[t>0];before=t-1
    # Only compute features for event dates; no observation from an entry bar is used.
    own=np.zeros((len(names),len(t)),np.uint8);rates=np.full(own.shape,np.nan)
    for i in range(len(names)):
        vol=p["volume"][i];obs=np.flatnonzero(vol>0);c=p["close"][i]
        if not len(obs):continue
        sma=pd.Series(c[obs],index=obs).rolling(60).mean().reindex(before).to_numpy()
        own[i]|=np.isfinite(sma).astype(np.uint8)<<6
        own[i]|=(c[before]>sma).astype(np.uint8)
        counts=np.r_[0,np.cumsum(vol>0)];end=before+1
        ok=(before>=20)&(counts[end]-counts[np.maximum(0,end-21)]==21)
        kk=before[ok];rates[i,ok]=c[kk]/c[kk-20]-1
    market=pd.read_csv(BASE/"lifetime/market.txt",sep=" ").breadth.to_numpy()
    own|=((market[before]>=.5).astype(np.uint8)<<1)[None,:]
    quarters=ds[before].to_period("Q")
    for q in quarters.unique():
        indices=np.flatnonzero(quarters==q)
        for key,bit in [("p",2),("r",4)]:
            group=groups[str(q.ordinal)+key]
            for k in indices:
                values=rates[group,k];valid=(group>=0)&np.isfinite(values)
                n=valid.sum(1);enough=n>=5
                own[:,k]|=enough.astype(np.uint8)<<(bit+1)
                own[:,k]|=(enough&(((values>0)&valid).sum(1)>=.6*n)).astype(np.uint8)<<bit
    full=np.zeros((len(ds),len(names)),np.uint8);full[t]=own.T
    for clock,(ix,ts) in maps.items():
        with (OUT/f"votes_{clock}.bin").open("wb") as file:
            for k in range(0,len(ts),64):np.ascontiguousarray(full[np.ix_(ts[k:k+64],ix)]).tofile(file)
    print(len(t),"entry days with lagged votes",flush=True)


def run(tag,reset=False):
    a,b,years=PERIODS[tag];f,market,clock=sources(tag)
    raw=J/"indicator_selection/raw_open.bin" if clock=="present" else PREVIOUS/f"raw_{clock}.bin"
    prefix=f"size_{tag}"+("_reset" if reset else "")
    path=OUT/f"{prefix}.csv"
    parquet=OUT/f"{prefix}.parquet"
    if "--cached" in sys.argv:d=pd.read_parquet(parquet)
    else:
        subprocess.run([str(R/"runtime_layer/tmp/peer_size.exe"),str(f),str(market/"market.txt"),str(OUT/f"days_{clock}.txt"),
                        str(raw),str(OUT/f"votes_{clock}.bin"),a,b,str(path),"2024" if reset else "none"],check=True)
        d=pd.read_csv(path,low_memory=False);d.to_parquet(parquet,index=False)
    baseline=pd.read_parquet(PREVIOUS/f"budget_{tag}.parquet",filters=[("rule","==","prelast")])
    for rule in ("half","three_quarters","full","slow"):
        prior=baseline[baseline.sizing.eq(rule)].set_index(["symbol","mode"]).sort_index()
        new=d[d.rule.eq(rule)].set_index(["symbol","mode"]).sort_index()
        for field in ("nav","mdd","buys","sells","weight","fees"):np.testing.assert_allclose(new[field],prior[field],rtol=1e-10,atol=1e-8)
    assert d.nav.min()>-1e-9
    d["nav"]=d.nav.clip(lower=0)
    rows=[]
    for (rule,mode),g in d.groupby(["rule","mode"]):
        z=g[g.quoted.gt(0) if tag=="lifetime" else g.ready.eq(1)].set_index("symbol")
        old=d[(d.rule=="three_quarters")&(d["mode"]==mode)].set_index("symbol").loc[z.index]
        ann=lifetime_cagr(z.nav,z.anchor,b) if tag=="lifetime" else (z.nav**(1/years)-1 if years else None)
        rows.append(dict(period=tag,rule=rule,mode=mode,n=len(z),positive=int(z.nav.gt(1+1e-10).sum()),
                     no_entries=int(z.buys.eq(0).sum()),median=z.nav.median()-1,median_cagr=ann.median() if ann is not None else None,
                     mdd=z.mdd.median(),q90_mdd=z.mdd.quantile(.9),worst=z.nav.min()-1,
                     joint=int((ann.gt(.20)&z.mdd.le(.15)).sum()) if ann is not None else None,
                     avg_weight=z.weight.mean(),buys=z.buys.median(),better=int(z.nav.gt(old.nav+1e-10).sum()),
                     better_both=int((z.nav.gt(old.nav+1e-10)&z.mdd.lt(old.mdd-1e-10)).sum())))
    print(prefix,"incumbents matched",flush=True)
    return rows


def main():
    if "--cached" not in sys.argv:prepare()
    with ThreadPoolExecutor(max_workers=2) as pool:rows=[r for block in pool.map(run,["main","early","old","reserved","extension","lifetime"]) for r in block]
    pd.DataFrame(rows).to_csv(HERE/"sizing_results.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(run("main",True)).to_csv(HERE/"sizing_neutral2024.csv",index=False,encoding="utf-8-sig")


if __name__=="__main__":main()
