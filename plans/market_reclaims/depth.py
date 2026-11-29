from concurrent.futures import ThreadPoolExecutor
import sys
import numpy as np
import pandas as pd
from market_recovery import BASE,OUT,HERE,PERIODS,tape,calendar_mask
from research_run import replay,summary


def generate():
    g=pd.read_parquet(OUT/"range_metrics.parquet");ds=g.index
    index=g.ew_index
    below=index.shift()/index.rolling(60).max().shift()-1
    fast=index.pct_change(5).shift()<=-.05
    avg=index.rolling(120).mean().shift()
    breadth=pd.read_csv(BASE/"lifetime/market.txt",sep=" ").set_index(ds).breadth.shift()
    big=(g.deep_low_rate>=.6)&(g.deep_recovery_rate>=.6);dip=below<=-.10
    rec=(g.new_low_rate>=.35)&(g.recovery_rate>=.6)&(g.upper_rate>=.6)&dip
    raw=pd.DataFrame(dict(intraday=big,dip10=big&dip,shallow=big&below.gt(-.10),fast=big&fast,
            above120=big&index.shift().ge(avg),below120=big&index.shift().lt(avg),
            wide_breadth=big&breadth.ge(.5),narrow_breadth=big&breadth.lt(.5),reclaim_dip=rec,dual=big|rec),index=ds)
    cal=raw.copy();allow=calendar_mask(ds)&np.r_[calendar_mask(ds)[1:],False]
    for key in raw:
        last=-100;mask=np.zeros(len(ds),bool)
        for t in np.flatnonzero(raw[key]&allow):
            if t-last>10:mask[t]=True;last=t
        cal[key]=mask
    union=cal.pop("dual")
    cal["dual_main"]=union&big;cal["dual_secondary"]=union&~big
    cal["condition"]=dip
    assert cal.intraday.equals(pd.read_parquet(OUT/"range_events.parquet").intraday)
    cal.to_parquet(OUT/"depth_events.parquet")
    for clock in ("present","old","reserved","lifetime"):tape(clock,cal,"depth")
    diag=pd.DataFrame(dict(signal=ds,lag_drawdown60=below,lag_five=index.pct_change(5).shift(),market_breadth=breadth,
                           primary=cal.intraday,additional=cal.dual_secondary))
    diag[diag.primary|diag.additional].to_csv(HERE/"depth_dates.csv",index=False,encoding="utf-8-sig")


def run(stage):
    a,b,y=PERIODS[stage];d=replay(stage,a,b,"depth_"+stage,"depth",schedule="depth")
    previous=pd.read_parquet(OUT/f"range_{stage}.parquet")
    for k,source in (("intraday","intraday"),("twenty","intraday20"),("wide","intraday12")):
        q=previous[previous.rule==source].set_index(["symbol","account","mode"]).sort_index()
        z=d[(d.rule==k)&d.account.isin(q.index.get_level_values("account"))].set_index(q.index.names).sort_index()
        assert q.index.equals(z.index)
        for f in ("nav","mdd","buys","new_buys"):np.testing.assert_allclose(q[f],z[f],atol=1e-10,rtol=1e-10)
    rows=summary(d,stage,y,b,"observed")
    if stage!="lifetime":rows+=summary(d,stage,y,b,"inception")
    return rows


def omission():
    cal=pd.read_parquet(OUT/"depth_events.parquet");ds=cal.index;rows=[]
    for stage in ("main","extension"):
        a,b,y=PERIODS[stage];selected=(ds>=pd.Timestamp(a))&(ds<=pd.Timestamp(b))&(cal.intraday|cal.dual_secondary)
        dates=ds[selected];cases=["full",*dates.strftime("%Y-%m-%d"),"new_2024"]
        for i,skip in enumerate(cases):
            z=cal.copy()
            if skip=="new_2024":z.loc[z.index.year==2024,:]=False
            elif i:z.loc[pd.Timestamp(skip),:]=False
            key=f"depth_except_{stage}_{i}";tape("present",z,key)
            flags=("none","holidays","whole_year") if stage=="main" and skip in ("full","new_2024") else ("none",)
            for flag in flags:
                d=replay(stage,a,b,key+"_"+flag,"depth_quick",flag,key)
                rows.extend([dict(omit_signal=skip,omit_baseline=flag,**r) for r in summary(d,stage,y,b,"inception")])
    pd.DataFrame(rows).to_csv(HERE/"depth_omissions.csv",index=False,encoding="utf-8-sig")


def annual(yr):
    stage=next(k for k,(a,b,_) in PERIODS.items() if k!="lifetime" and int(a)<=yr<=int(b[:4]))
    b=min(f"{yr}-12-31",PERIODS[stage][1])
    d=replay(stage,str(yr),b,"depth_"+str(yr),"depth_quick",schedule="depth")
    return summary(d,str(yr),None if yr==2026 else 1,b,"inception")


def main():
    if "--omissions" in sys.argv:omission();return
    if "--annual" in sys.argv:
        with ThreadPoolExecutor(max_workers=2) as pool:rows=[r for g in pool.map(annual,range(1997,2027)) for r in g]
        pd.DataFrame(rows).to_csv(HERE/"depth_years.csv",index=False,encoding="utf-8-sig");return
    generate()
    with ThreadPoolExecutor(max_workers=2) as pool:rows=[r for g in pool.map(run,["main","early","old","reserved","extension","lifetime"]) for r in g]
    pd.DataFrame(rows).to_csv(HERE/"depth_results.csv",index=False,encoding="utf-8-sig")


if __name__=="__main__":main()
