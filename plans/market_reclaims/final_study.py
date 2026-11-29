from concurrent.futures import ThreadPoolExecutor
import sys
import numpy as np
import pandas as pd
from market_recovery import HERE,OUT,BASE,PERIODS,dump,lifetime_cagr
from research_run import replay,summary
from failure import schedule


def period(stage):
    a,b,y=PERIODS[stage];d=replay(stage,a,b,"final_"+stage,"final",schedule="failure")
    old=pd.read_parquet(OUT/f"failure_{stage}.parquet",filters=[("rule","==","stop8_long")]).set_index(["symbol","account","mode"]).sort_index()
    z=d[d.rule=="longstop"].set_index(old.index.names).sort_index()
    assert old.index.equals(z.index)
    for col in ("nav","mdd","buys","sells","new_buys"):np.testing.assert_allclose(z[col],old[col],atol=1e-10,rtol=1e-10)
    low=pd.read_parquet(BASE/f"peer_confirmation/price_{stage}.parquet",filters=[("rule","==","recent_exit")]).set_index(["symbol","mode"]).sort_index()
    c=d[(d.rule=="base_filtered")&(d.account=="plus100")].set_index(low.index.names).sort_index()
    for col in ("nav","mdd","buys","sells"):np.testing.assert_allclose(c[col],low[col],atol=1e-10,rtol=1e-10)
    rows=summary(d,stage,y,b,"observed")
    if stage!="lifetime":rows+=summary(d,stage,y,b,"inception")
    print(stage,flush=True);return rows


def yearly(yr):
    stage=next(k for k,(a,b,_) in PERIODS.items() if k!="lifetime" and int(a)<=yr<=int(b[:4]))
    lots="--lots" in sys.argv
    b=min(f"{yr}-12-31",PERIODS[stage][1]);d=replay(stage,str(yr),b,("final_lot_" if lots else "final_")+str(yr),"final_lot" if lots else "final_quick",schedule="failure")
    return summary(d,str(yr),1 if yr<2026 else None,b,"inception")


def sensitivity():
    rows=[]
    lots="--lots" in sys.argv
    cal=pd.read_parquet(OUT/"range_events.parquet")[["intraday"]];ds=cal.index
    for stage in ("main","extension"):
        a,b,y=PERIODS[stage];events=ds[cal.intraday&(ds>=pd.Timestamp(a))&(ds<=pd.Timestamp(b))]
        # Also check the latest window without every additional entry.
        for j,key in enumerate(["full",*events.strftime("%Y-%m-%d"),"all_new"]):
            s=cal.copy()
            if key=="all_new":s[:]=False
            elif j:s.loc[pd.Timestamp(key)]=False
            prefix=f"finaldrop_{'lot_' if lots else ''}{stage}_{j}";schedule(s,prefix,["present"])
            flags=["none","holidays","whole_year"] if stage=="main" and j==0 else ["none"]
            for flag in flags:
                d=replay(stage,a,b,prefix+"_"+flag,"final_lot" if lots else "final_quick",flag,prefix)
                rows.extend([dict(omitted=key,baseline_omitted=flag,**r) for r in summary(d,stage,y,b,"inception")])
    pd.DataFrame(rows).to_csv(HERE/("lot_omissions.csv" if lots else "final_omissions.csv"),index=False,encoding="utf-8-sig")


def capital():
    rows=[];a,b,y=PERIODS["main"]
    for C in (10000,30000,100000,500000):
        d=pd.read_parquet(OUT/"final_main.parquet") if C==100000 else replay("main",a,b,f"capital_{C}","final",schedule="failure",capital=C)
        rows.extend([dict(capital=C,**r) for r in summary(d[d["mode"]==3],"main",y,b,"inception")])
    pd.DataFrame(rows).to_csv(HERE/"capital.csv",index=False,encoding="utf-8-sig")


def main():
    if "--friction" in sys.argv:
        def test(tag):
            a,b,y=PERIODS[tag]
            d=replay(tag,a,b,"friction_"+tag,"final_friction",schedule="failure")
            return summary(d,tag,y,b,"observed" if tag=="lifetime" else "inception")
        with ThreadPoolExecutor(max_workers=2) as pool:rows=[r for g in pool.map(test,PERIODS) for r in g]
        pd.DataFrame(rows).to_csv(HERE/"combined_friction.csv",index=False,encoding="utf-8-sig")
    elif "--year" in sys.argv:
        with ThreadPoolExecutor(max_workers=2) as pool:rows=[r for g in pool.map(yearly,range(1997,2027)) for r in g]
        pd.DataFrame(rows).to_csv(HERE/("lot_years.csv" if "--lots" in sys.argv else "final_years.csv"),index=False,encoding="utf-8-sig")
    elif "--omit" in sys.argv:sensitivity()
    elif "--capital" in sys.argv:capital()
    else:
        with ThreadPoolExecutor(max_workers=2) as pool:rows=[r for g in pool.map(period,["main","early","extension","old","reserved","lifetime"]) for r in g]
        pd.DataFrame(rows).to_csv(HERE/"final_results.csv",index=False,encoding="utf-8-sig")


if __name__=="__main__":main()
