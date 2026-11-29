from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"market_reclaims"))
from market_recovery import OUT as PRIOR,BASE,PREVIOUS,J,R,PERIODS,sources,lifetime_cagr,dump,sha

OUT=BASE/"staged_recovery"
OUT.mkdir(exist_ok=True)
EXE=R/"runtime_layer/tmp/stage_reclaim.exe"


def replay(stage,start,end,label,capital=100000,quick=False,omit="none"):
    folder,mkt,clock=sources(stage)
    raw=J/"indicator_selection/raw_open.bin" if clock=="present" else PREVIOUS/f"raw_{clock}.bin"
    result=OUT/f"{label}.csv"
    subprocess.run([str(EXE),str(folder),str(mkt/"market.txt"),str(PRIOR/f"failure_{clock}.txt"),
                    str(raw),start,end,str(result),str(OUT/f"episodes_{label}.csv"),"quick" if quick else str(capital),omit],check=True)
    data=pd.read_csv(result,low_memory=False)
    data.to_parquet(OUT/f"{label}.parquet",index=False)
    return data


def summarize(d,stage,years,end,sample):
    base=d[d.rule=="full"].set_index(["symbol","mode"])
    d=d[d.ready.eq(1) if sample=="inception" else d.quoted.gt(0)]
    out=[]
    for (key,mode),g in d.groupby(["rule","mode"]):
        z=g.set_index("symbol");ref=base.xs(mode,level=1).loc[z.index]
        ann=lifetime_cagr(z.nav,z.anchor,end) if stage=="lifetime" else (z.nav**(1/years)-1 if years else None)
        higher=z.nav.gt(ref.nav+1e-10);lower=z.mdd.lt(ref.mdd-1e-10)
        out.append(dict(period=stage,sample=sample,rule=key,mode=mode,n=len(z),positive=int((z.nav>1+1e-10).sum()),
                never=int(z.buys.eq(0).sum()),median=z.nav.median()-1,cagr=ann.median() if ann is not None else None,
                ann_n=int(ann.notna().sum()) if ann is not None else 0,mdd=z.mdd.median(),
                joint=int(((ann>.20)&z.mdd.le(.15)).sum()) if ann is not None else None,
                above20=int((ann>.2).sum()) if ann is not None else None,dd_above15=z.mdd.gt(.15).sum(),
                q10=z.nav.quantile(.1)-1,worst=z.nav.min()-1,q90_dd=z.mdd.quantile(.9),
                buys=z.buys.median(),entries=z.entries.median(),adds=z.adds.median(),added_some=z.adds.gt(0).sum(),
                locked_partial=int(z.locked.sum()),weight=z.weight.mean(),higher=int(higher.sum()),lower=int(lower.sum()),
                both=int((higher&lower).sum())))
    return out


def window(stage):
    a,b,y=PERIODS[stage];d=replay(stage,a,b,stage)
    z=d[d.rule.isin(["base","full"])].copy()
    for rule,other in [("full","confirm_filtered"),("base","base_filtered")]:
        v=z[z.rule==rule].set_index(["symbol","mode"]).sort_index()
        refs=[]
        for f in [PRIOR/f"final_{stage}.parquet",PRIOR/f"friction_{stage}.parquet"]:
            refs.append(pd.read_parquet(f,filters=[("rule","==",other),("account","==","plus100")]))
        c=pd.concat(refs).set_index(v.index.names).sort_index()
        assert c.index.equals(v.index)
        for field in ("nav","mdd","buys","sells","weight","quoted","ready"):
            np.testing.assert_allclose(v[field],c[field],atol=1e-9,rtol=1e-10)
    out=summarize(d,stage,y,b,"observed")
    if stage!="lifetime":out+=summarize(d,stage,y,b,"inception")
    print(stage,"baselines agree",flush=True);return out


def yearly(year):
    tag=next(k for k,(a,b,_) in PERIODS.items() if k!="lifetime" and int(a)<=year<=int(b[:4]))
    end=min(f"{year}-12-31",PERIODS[tag][1]);d=replay(tag,str(year),end,str(year),quick=True)
    return summarize(d,str(year),1 if year<2026 else None,end,"inception")


def tests():
    jobs=[]
    for tag in ("main","extension"):
        a,b,y=PERIODS[tag]
        cal=pd.read_csv(HERE.parent/"market_reclaims/range_dates.csv")
        candidates=cal[cal.rule.eq("intraday")&cal.entry.between(a,b)].entry.tolist()
        for exc in [*candidates,*(["holidays"] if tag=="main" else [])]:
            jobs.append((tag,a,b,y,exc))
    def one(job):
        tag,a,b,y,exc=job;d=replay(tag,a,b,f"{tag}_{exc}",quick=True,omit=exc)
        return [dict(omitted=exc,**r) for r in summarize(d,tag,y,b,"inception")]
    with ThreadPoolExecutor(max_workers=2) as pool:rows=[r for block in pool.map(one,jobs) for r in block]
    pd.DataFrame(rows).to_csv(HERE/"omissions.csv",index=False,encoding="utf-8-sig")
    data=[]
    for amount in (10000,30000,100000,500000):
        d=pd.read_parquet(OUT/"main.parquet") if amount==100000 else replay("main","2022","2025-12-31",f"capital_{amount}",capital=amount)
        data.extend([dict(capital=amount,**r) for r in summarize(d[d["mode"]==3],"main",4,"2025-12-31","inception")])
    pd.DataFrame(data).to_csv(HERE/"capital.csv",index=False,encoding="utf-8-sig")


def main():
    if "--year" in sys.argv:
        with ThreadPoolExecutor(max_workers=2) as pool:rows=[r for g in pool.map(yearly,range(1997,2027)) for r in g]
        pd.DataFrame(rows).to_csv(HERE/"annual.csv",index=False,encoding="utf-8-sig")
    elif "--tests" in sys.argv:tests()
    else:
        with ThreadPoolExecutor(max_workers=2) as pool:rows=[r for g in pool.map(window,["main","early","extension","old","reserved","lifetime"]) for r in g]
        pd.DataFrame(rows).to_csv(HERE/"results.csv",index=False,encoding="utf-8-sig")


if __name__=="__main__":main()
