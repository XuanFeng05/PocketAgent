from concurrent.futures import ThreadPoolExecutor
import subprocess
import sys

import numpy as np
import pandas as pd
from market_recovery import HERE,OUT,PREVIOUS,J,R,PERIODS,sources,lifetime_cagr,dump,BASE


def replay(stage,a,b,label,option="all",omit="none",schedule="days",capital=100000):
    f,market,clock=sources(stage);raw=J/"indicator_selection/raw_open.bin" if clock=="present" else PREVIOUS/f"raw_{clock}.bin"
    path=OUT/f"{label}.csv"
    subprocess.run([str(R/"runtime_layer/tmp/market_reclaim.exe"),str(f),str(market/"market.txt"),str(OUT/f"{schedule}_{clock}.txt"),
                   str(raw),a,b,str(path),option,omit,str(capital)],check=True)
    d=pd.read_csv(path,low_memory=False);d.to_parquet(OUT/f"{label}.parquet",index=False)
    return d


def summary(d,stage,y,end,sample):
    base=d[d.account=="base"].set_index(["symbol","mode"])
    if sample=="inception":d=d[d.ready==1]
    else:d=d[d.quoted>0]
    rows=[]
    for (key,account,mode),v in d.groupby(["rule","account","mode"]):
        v=v.set_index("symbol");ref=base.xs(mode,level=1).loc[v.index]
        ann=lifetime_cagr(v.nav,v.anchor,end) if stage=="lifetime" else v.nav**(1/y)-1 if y else None
        higher=v.nav.gt(ref.nav+1e-10);lower=v.mdd.lt(ref.mdd-1e-10)
        rows.append(dict(period=stage,rule=key,account=account,mode=mode,sample=sample,n=len(v),positive=int(v.nav.gt(1+1e-10).sum()),
                         never=int(v.buys.eq(0).sum()),median=v.nav.median()-1,cagr=ann.median() if ann is not None else None,mdd=v.mdd.median(),
                         joint=int((ann.gt(.20)&v.mdd.le(.15)).sum()) if ann is not None else None,above_dd15=int(v.mdd.gt(.15).sum()),
                         q10=v.nav.quantile(.1)-1,worst=v.nav.min()-1,q90_dd=v.mdd.quantile(.9),buys=v.buys.median(),
                         added=v.new_buys.median(),overlap=v.old_blocked.median(),mean_weight=v.weight.mean(),higher=int(higher.sum()),
                         lower_dd=int(lower.sum()),improved_both=int((higher&lower).sum())))
    return rows


def period(tag):
    a,b,y=PERIODS[tag];d=replay(tag,a,b,tag)
    old=pd.read_parquet(BASE/f"peer_confirmation/size_{tag}.parquet",filters=[("rule","==","holiday_full")]).set_index(["symbol","mode"]).sort_index()
    current=d[d.account=="base"].set_index(["symbol","mode"]).sort_index()
    assert old.index.equals(current.index)
    for field in ("nav","mdd","buys","sells","weight"):np.testing.assert_allclose(old[field],current[field],rtol=1e-10,atol=1e-10)
    rows=summary(d,tag,y,b,"observed")
    if tag!="lifetime":rows+=summary(d,tag,y,b,"inception")
    print(tag,"baseline matched",len(current),flush=True)
    return rows


def main():
    if "--annual" in sys.argv:
        def year(yr):
            tag=next(k for k,(a,b,_) in PERIODS.items() if k!="lifetime" and int(a)<=yr<=int(b[:4]))
            b=min(f"{yr}-12-31",PERIODS[tag][1])
            d=replay(tag,str(yr),b,str(yr),"quick")
            return summary(d,str(yr),1 if yr<2026 else None,b,"inception")
        with ThreadPoolExecutor(max_workers=2) as pool:rows=[r for group in pool.map(year,range(1997,2027)) for r in group]
        pd.DataFrame(rows).to_csv(HERE/"years.csv",index=False,encoding="utf-8-sig");return
    with ThreadPoolExecutor(max_workers=2) as pool:rows=[r for group in pool.map(period,["main","extension","early","old","reserved","lifetime"]) for r in group]
    pd.DataFrame(rows).to_csv(HERE/"results.csv",index=False,encoding="utf-8-sig")
    rows=[]
    for exc in ("new","holidays","whole_year"):
        d=replay("main","2022","2025-12-31","except_"+exc,"quick",exc)
        rows.extend(summary(d,exc,4,"2025-12-31","inception"))
    pd.DataFrame(rows).to_csv(HERE/"omissions.csv",index=False,encoding="utf-8-sig")


if __name__=="__main__":main()
