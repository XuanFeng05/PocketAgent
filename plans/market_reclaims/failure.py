from concurrent.futures import ThreadPoolExecutor
import sys
import numpy as np
import pandas as pd
from market_recovery import HERE,OUT,PERIODS,tape
from research_run import replay,summary


def schedule(cal,prefix,clocks):
    idx=pd.read_parquet(OUT/"daily.parquet").ew_index
    for clock in clocks:
        tape(clock,cal,prefix)
        path=OUT/f"{prefix}_{clock}.txt"
        t=pd.read_csv(path,sep=" ");t["index"]=idx.reindex(pd.to_datetime(t.date)).to_numpy()
        assert np.isfinite(t["index"]).all()
        t.to_csv(path,sep=" ",index=False)


def regular(stage):
    a,b,y=PERIODS[stage];d=replay(stage,a,b,"failure_"+stage,"failure",schedule="failure")
    ref=pd.read_parquet(OUT/f"depth_{stage}.parquet")
    z=d[d.rule.isin(["base","twenty"])].set_index(["symbol","rule","account","mode"]).sort_index()
    old=ref[ref.rule.isin(["base","twenty"])&ref.account.isin(z.index.get_level_values("account"))].set_index(z.index.names).sort_index()
    assert old.index.equals(z.index)
    for c in ("nav","mdd","new_buys","buys"):np.testing.assert_allclose(old[c],z[c],atol=1e-10,rtol=1e-10)
    rows=summary(d,stage,y,b,"observed")
    if stage!="lifetime":rows+=summary(d,stage,y,b,"inception")
    print(stage,flush=True);return rows


def year(yr):
    stage=next(k for k,(a,b,_) in PERIODS.items() if k!="lifetime" and int(a)<=yr<=int(b[:4]))
    b=min(f"{yr}-12-31",PERIODS[stage][1])
    d=replay(stage,str(yr),b,"failure_"+str(yr),"failure_quick",schedule="failure")
    return summary(d,str(yr),None if yr==2026 else 1,b,"inception")


def main():
    cal=pd.read_parquet(OUT/"range_events.parquet")[["intraday"]]
    if "--annual" in sys.argv:
        with ThreadPoolExecutor(max_workers=2) as pool:rows=[r for g in pool.map(year,range(1997,2027)) for r in g]
        pd.DataFrame(rows).to_csv(HERE/"failure_years.csv",index=False,encoding="utf-8-sig");return
    if "--omit" in sys.argv:
        rows=[]
        for stage in ("main","extension"):
            a,b,y=PERIODS[stage];ds=cal.index
            dates=ds[cal.intraday&(ds>=pd.Timestamp(a))&(ds<=pd.Timestamp(b))]
            for n,key in enumerate(["full",*dates.strftime("%Y-%m-%d")]):
                s=cal.copy()
                if n:s.loc[pd.Timestamp(key),"intraday"]=False
                pre=f"failure_drop_{stage}_{n}";schedule(s,pre,["present"])
                for flag in (["none","holidays","whole_year"] if not n and stage=="main" else ["none"]):
                    z=replay(stage,a,b,pre+flag,"failure_quick",flag,pre)
                    rows.extend([dict(omit_signal=key,omit_baseline=flag,**r) for r in summary(z,stage,y,b,"inception")])
        pd.DataFrame(rows).to_csv(HERE/"failure_omissions.csv",index=False,encoding="utf-8-sig");return
    schedule(cal,"failure",("present","old","reserved","lifetime"))
    with ThreadPoolExecutor(max_workers=2) as pool:rows=[r for g in pool.map(regular,["main","extension","early","old","reserved","lifetime"]) for r in g]
    pd.DataFrame(rows).to_csv(HERE/"failure_results.csv",index=False,encoding="utf-8-sig")


if __name__=="__main__":main()
