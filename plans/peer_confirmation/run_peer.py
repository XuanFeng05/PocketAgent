from concurrent.futures import ThreadPoolExecutor
import subprocess
import sys

import numpy as np
import pandas as pd
from peer_data import HERE,OUT,BASE,PREVIOUS,PERIODS,R,J,sources,summarize,dump
from study import lifetime_cagr


def execute(stage,tag,a,b,quick=False,omit="none",matched=False):
    folder,market,clock=sources(stage)
    prefix="matched_" if matched else ""
    name=prefix+tag
    result=OUT/f"{name}.csv"
    subprocess.run([str(R/"runtime_layer/tmp/peer_book.exe"),str(folder),str(market/"market.txt"),
                    str(OUT/f"days_{clock}.txt"),str(OUT/f"{prefix}signals_{clock}.bin"),a,b,str(result),
                    str(OUT/f"trades_{name}.csv"),omit,"primary" if quick else "all"],check=True)
    d=pd.read_csv(result,low_memory=False);d.to_parquet(OUT/f"{name}.parquet",index=False)
    return d


def ceiling(log,base,tag,b,years):
    rows=[]
    for rule,events in log.groupby("rule"):
        ref=base[(base.rule==rule)&(base.account=="alone")&(base["mode"]==0)].set_index("symbol")
        mask=ref.quoted.gt(0) if tag=="lifetime" else ref.ready.eq(1)
        eligible=ref[mask]
        assert (events.best>=events.net-1e-10).all()
        for label,col,skip in [("actual","net",False),("buy_only","net",True),("sell_only","best",False),("both","best",True)]:
            factors=1+(events[col].clip(lower=0) if skip else events[col])
            nav=factors.groupby(events.symbol).prod().reindex(ref.index,fill_value=1.)
            if label=="actual":
                np.testing.assert_allclose(nav,ref.nav,rtol=1e-10,atol=1e-11)
                np.testing.assert_array_equal(events.groupby("symbol").size().reindex(ref.index,fill_value=0),ref.buys)
            z=nav.loc[eligible.index]
            ann=lifetime_cagr(z,eligible.anchor,b) if tag=="lifetime" else z**(1/years)-1 if years else None
            rows.append(dict(period=tag,rule=rule,variant=label,n=len(z),median=z.median()-1,
                        median_cagr=ann.median() if ann is not None else None,
                        above20=int((ann>.2).sum()) if ann is not None else None,buys_median=eligible.buys.median()))
    return rows


def regular(stage,matched):
    a,b,years=PERIODS[stage]
    d=execute(stage,stage,a,b,quick=matched,matched=matched)
    old=pd.read_parquet(PREVIOUS/f"before_{stage}.parquet",filters=[("rule","==","nat_pre_both"),("style","==",1)])
    base=d[d.account=="base"].set_index(["symbol","mode"]).sort_index()
    old=old[old["mode"].isin(d["mode"].unique())].set_index(["symbol","mode"]).sort_index()
    assert old.index.equals(base.index)
    for col in ("nav","mdd","ready","quoted"):np.testing.assert_allclose(old[col],base[col],rtol=1e-10,atol=1e-10)
    log=pd.read_csv(OUT/f"trades_{'matched_' if matched else ''}{stage}.csv",low_memory=False)
    print(stage, "book matches incumbent",len(base),flush=True)
    return summarize(d,stage,years,b,stage=="lifetime"),ceiling(log,d,stage,b,years)


def annual(year):
    stage=next(k for k,(a,b,_) in PERIODS.items() if k!="lifetime" and int(a)<=year<=int(b[:4]))
    end=min(PERIODS[stage][1],f"{year}-12-31")
    d=execute(stage,str(year),str(year),end,quick=True)
    return [r for r in summarize(d,str(year),None,end) if r["sample"]=="inception"]


def main():
    for clock in ["present","lifetime","reserved","old"]:
        s=pd.read_csv(PREVIOUS/f"before_{clock}.txt",sep=" ",usecols=["date","nat_pre_both"])
        s.to_csv(OUT/f"days_{clock}.txt",sep=" ",index=False)
    if "--annual" in sys.argv:
        with ThreadPoolExecutor(max_workers=2) as pool:rows=[r for batch in pool.map(annual,range(1997,2027)) for r in batch]
        pd.DataFrame(rows).to_csv(HERE/"years.csv",index=False,encoding="utf-8-sig");return
    matched="--matched" in sys.argv;prefix="matched_" if matched else ""
    with ThreadPoolExecutor(max_workers=2) as pool:
        runs=list(pool.map(lambda k:regular(k,matched),["main","extension","early","old","reserved","lifetime"]))
    rows=[r for g,_ in runs for r in g]
    pd.DataFrame(rows).to_csv(HERE/f"{prefix}results.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame([r for _,o in runs for r in o]).to_csv(HERE/f"{prefix}ceiling.csv",index=False,encoding="utf-8-sig")
    if not matched:
        d=execute("main","without_2024","2022","2025-12-31",quick=True,omit="2024")
        pd.DataFrame(summarize(d,"without_2024",4,"2025-12-31")).to_csv(HERE/"without_2024.csv",index=False,encoding="utf-8-sig")


if __name__=="__main__":main()
