"""Run ordinary-session experiments on local pre-adjusted SH/SZ histories."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"single_stock_overlay"))
from study import BASE, OUT as PREVIOUS, J, R, PERIODS, lifetime_cagr, dump, sha

OUT=BASE/"ordinary_pullbacks"
OUT.mkdir(exist_ok=True)
EXEC=R/"runtime_layer/tmp/ordinary_pullbacks.exe"


def sources(stage):
    if stage=="old":return BASE/"historical",BASE/"historical","old"
    if stage in ("reserved","lifetime"):return BASE/stage,BASE/stage,stage
    return J/"all",BASE,"present"


def execute(stage, start, end, label, primary=False, exclude="none"):
    folder,climate,clock=sources(stage)
    file=OUT/f"{label}.csv"
    subprocess.run([str(EXEC),str(folder),str(climate/"market.txt"),str(OUT/f"calendar_{clock}.txt"),
                    start,end,str(file),str(OUT/f"events_{label}.csv"),exclude,"primary" if primary else "all"],check=True)
    data=pd.read_csv(file,low_memory=False)
    data.to_parquet(OUT/f"{label}.parquet",index=False)
    return data


def summarize(data,stage,years,end,whole=False):
    base=data[data.account=="base"].set_index(["symbol","mode"])
    rows=[]
    for (policy,account,mode),g in data.groupby(["rule","account","mode"]):
        populations={"inception":g.ready.eq(1),"observed":g.quoted.gt(0)} if not whole else {"observed":g.quoted.gt(0)}
        for sample,group in populations.items():
            z=g[group].set_index("symbol")
            ref=base.xs(mode,level="mode").loc[z.index]
            ann=z.nav**(1/years)-1 if years else pd.Series(np.nan,index=z.index)
            if whole:ann=lifetime_cagr(z.nav,z.anchor,end)
            win=z.nav.gt(1+1e-10);loss=z.nav.lt(1-1e-10)
            rows.append(dict(period=stage,rule=policy,account=account,mode=mode,sample=sample,n=len(z),
                 positive=int(win.sum()),negative=int(loss.sum()),never=int(z.buys.eq(0).sum()),positive_rate=win.mean(),
                 median=z.nav.median()-1,median_cagr=ann.median() if ann.notna().any() else None,annualized=ann.notna().sum(),
                 median_mdd=z.mdd.median(),q90_mdd=z.mdd.quantile(.9),joint=int((ann.gt(.20)&z.mdd.le(.15)).sum()) if ann.notna().any() else None,
                 worst=z.nav.min()-1,q10=z.nav.quantile(.1)-1,buys=z.buys.median(),extra_buys=z.extra_buys.median(),
                 higher=int(z.nav.gt(ref.nav+1e-10).sum()),joint_improved=int((z.nav.gt(ref.nav+1e-10)&z.mdd.lt(ref.mdd-1e-10)).sum()),
                 rescued=int((ref.nav.lt(1-1e-10)&win).sum()),lost=int((ref.nav.gt(1+1e-10)&loss).sum())))
    return rows


def regular(stage):
    a,b,yrs=PERIODS[stage]
    d=execute(stage,a,b,stage)
    base=d[d.account=="base"].set_index(["symbol","mode"]).sort_index()
    previous=pd.read_parquet(PREVIOUS/f"before_{stage}.parquet",filters=[("rule","==","nat_pre_both"),("style","==",1)]).set_index(["symbol","mode"]).sort_index()
    assert previous.index.equals(base.index)
    for col in ("ready","quoted","nav","mdd"):
        np.testing.assert_allclose(base[col],previous[col],atol=1e-10,rtol=1e-11)
    print(stage,"previous strategy matched",len(base),flush=True)
    return summarize(d,stage,yrs,b,stage=="lifetime")


def annual(year):
    stage=next(k for k,(a,b,_) in PERIODS.items() if k!="lifetime" and int(a)<=year<=int(b[:4]))
    end=min(f"{year}-12-31",PERIODS[stage][1])
    d=execute(stage,str(year),end,str(year),primary=True)
    return [r for r in summarize(d,str(year),None,end) if r["sample"]=="inception"]


def main():
    for key in ("present","reserved","old","lifetime"):
        clock=pd.read_csv(PREVIOUS/f"before_{key}.txt",sep=" ",usecols=["date","nat_pre_both"])
        clock.to_csv(OUT/f"calendar_{key}.txt",sep=" ",index=False)
    if "--annual" in sys.argv:
        with ThreadPoolExecutor(max_workers=2) as pool:
            rows=[r for batch in pool.map(annual,range(1997,2027)) for r in batch]
        pd.DataFrame(rows).to_csv(HERE/"years.csv",index=False,encoding="utf-8-sig")
        return
    with ThreadPoolExecutor(max_workers=2) as pool:
        rows=[r for result in pool.map(regular,["main","extension","early","old","reserved","lifetime"]) for r in result]
    df=pd.DataFrame(rows)
    df.to_csv(HERE/"comparison.csv",index=False,encoding="utf-8-sig")
    omit=execute("main",*PERIODS["main"][:2],"main_without_2024",primary=True,exclude="2024")
    pd.DataFrame(summarize(omit,"main_without_2024",4,"2025-12-31")).to_csv(HERE/"without_2024.csv",index=False,encoding="utf-8-sig")
    e=pd.read_csv(OUT/"events_lifetime.csv",parse_dates=["entry","exit"],low_memory=False)
    e["year"]=e.entry.dt.year
    rows=[]
    for year,frame in [*e.groupby("year"),("all",e)]:
        closed=frame[frame.closed==1]
        rows.append(dict(year=year,buys=len(frame),closed=len(closed),stocks=frame.symbol.nunique(),
                         preopen_median=frame.preopen.median(),first_day_median=frame.first_day.median(),
                         next_gap_median=frame.next_gap.median(),positive_closed=closed.net.gt(0).mean(),
                         net_closed_median=closed.net.median(),net_closed_mean=closed.net.mean()))
    pd.DataFrame(rows).to_csv(HERE/"trade_outcomes.csv",index=False,encoding="utf-8-sig")
    print(df.query("period=='main' and mode==0 and sample=='inception' and rule in ['turn5','base']").round(4).to_string(index=False))


if __name__=="__main__":main()
