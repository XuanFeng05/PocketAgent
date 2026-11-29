"""Trace the first early liquidation of each incumbent holding until its originally executable exit."""
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
import numpy as np
from managed_run import run
from shocks import HERE,OUT,PERIODS


def one(stage):
    a,b,y=PERIODS[stage]
    result=run(stage,a,b,stage,"spring_frozen_quick_trace")
    g=pd.read_parquet(OUT/f"trace_{stage}.parquet")
    choices=result[result.ready.eq(1) if stage!="lifetime" else result.quoted.gt(0)]
    rows=[];date_rows=[];cases=[]
    for rule,d in g.groupby("rule"):
        group=choices[choices.rule==rule];d=d[d.symbol.isin(group.symbol)].copy()
        assert group.added.sum()==len(d),(stage,rule,group.added.sum(),len(d))
        d["beats"]=d.advantage_in_initial_capital>1e-10
        rows.append(dict(period=stage,rule=rule,stocks=len(group),affected=d.symbol.nunique(),sales=len(d),unsettled=(d.closed==0).sum(),
            better=d.beats.sum(),worse=(d.advantage_in_initial_capital< -1e-10).sum(),net_advantage_per_sale=d.advantage_in_initial_capital.mean(),
            remaining_stock_median=((1+d.original_gross)/(1+d.early_gross)-1).median(),early_return_median=d.early_gross.median(),
            original_return_median=d.original_gross.median()))
        for dt,sub in d.groupby("signal"):
            date_rows.append(dict(period=stage,rule=rule,signal=dt,sales=len(sub),helped=sub.beats.sum(),
                                   net_advantage=sub.advantage_in_initial_capital.sum()/len(group)))
        if stage=="main":
            for label,sub in [("禾盛新材",d[d.symbol=="002290.SZ"]),("典型获益",d[d.beats]),("典型错过上涨",d[d.advantage_in_initial_capital<-1e-10])]:
                if not len(sub):continue
                by=sub.sort_values("advantage_in_initial_capital")
                for _,r in (sub if label=="禾盛新材" else by.iloc[[len(by)//2]]).iterrows():
                    cases.append(dict(selection=label,**r.to_dict()))
    return rows,date_rows,cases


def main():
    with ThreadPoolExecutor(max_workers=2) as pool:groups=list(pool.map(one,["main","early","old","reserved","extension","lifetime"]))
    for i,name in enumerate(["trace_summary","sale_dates","sale_cases"]):
        pd.DataFrame([r for g in groups for r in g[i]]).to_csv(HERE/f"{name}.csv",index=False,encoding="utf-8-sig")
    dates=pd.read_csv(HERE/"sale_dates.csv");rows=[]
    for stage in ("main","extension"):
        a,b,y=PERIODS[stage]
        for rule in ("close_breakout","sell10","volume_gap100"):
            signals=dates[(dates.period==stage)&(dates.rule==rule)].sort_values("net_advantage")
            for reason,dt in [("best",signals.iloc[-1].signal),("worst",signals.iloc[0].signal)]:
                d=run(stage,a,b,stage+"_"+rule+reason,"spring_gap_quick" if "gap" in rule else "spring_quick",omit=dt)
                z=d[d.ready.eq(1)&d.rule.eq(rule)]
                rows.append(dict(period=stage,rule=rule,omitted=dt,reason=reason,n=len(z),median=z.nav.median()-1,
                     cagr=z.nav.median()**(1/y)-1 if y else None,mdd=z.mdd.median(),
                     joint=int(((z.nav>1.2**y)&z.mdd.le(.15)).sum()) if y else None))
    pd.DataFrame(rows).to_csv(HERE/"sale_date_omissions.csv",index=False,encoding="utf-8-sig")


if __name__=="__main__":main()
