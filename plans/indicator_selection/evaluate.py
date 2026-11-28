"""Account-level metrics, regimes, concentration and rolling annual decisions."""
import subprocess
import sys

import numpy as np
import pandas as pd

from data import HERE,J,OUT,R,RULES,loadpan
from formation import SELECTORS,RANDOM


def metric(g, base, years, startcash=None):
    v=np.r_[1.,g.nav.to_numpy()/base]
    dd=1-v/np.maximum.accumulate(v);r=v[-1]-1
    cagr=(1+r)**(1/years)-1 if years else np.nan
    return dict(total=r,cagr=cagr,mdd=dd.max(),end_cash=g.cash.iloc[-1]/base,
                exposure=(1-g.cash/g.nav).mean(),buys=int(g.buys.sum()),sells=int(g.sells.sum()),
                trade_days=int((g.buys+g.sells>0).sum()),turnover=g.turnover.sum(),
                fees_on_initial=g.fees.sum()/base,blocked=int(g.blocked.sum()),
                passed=bool(cagr>.20 and dd.max()<=.15) if years else None)


def subset(group,start,end,years):
    mask=(group.date>=start)&(group.date<=end)
    i=np.flatnonzero(mask)
    if not len(i):return None
    base=group.nav.iloc[i[0]-1] if i[0] else 100000.
    return metric(group.iloc[i[0]:i[-1]+1],base,years)


def walk_forward():
    df=pd.read_csv(OUT/"continuous_curve.csv")
    eligible=[f"{r}/{s}/{o}/10" for r in RULES for s in SELECTORS for o in ("plain","combined")]
    groups={k:g for k,g in df[df.policy.isin(eligible)].groupby("policy")}
    results=[]
    for yr in range(2017,2027):
        start=f"{yr-3}-01-01";end=f"{yr-1}-12-31"
        candidates=[(key,subset(groups[key],start,end,3)) for key in sorted(groups)]
        candidates.sort(key=lambda p:-p[1]["cagr"])
        for name in ("highest","strict"):
            chosen=next(((key,m) for key,m in candidates if name=="highest" or m["passed"]),(None,None))
            key,m=chosen
            results.append(dict(policy=name,year=yr,choice=key or "cash",train_start=start,train_end=end,
                                train_cagr=m["cagr"] if m else None,train_mdd=m["mdd"] if m else None))
    d=pd.DataFrame(results);d.to_csv(HERE/"annual_choices.csv",index=False,encoding="utf-8-sig")
    d[["policy","year","choice"]].to_csv(OUT/"choices.txt",sep=" ",index=False,header=False)
    for prefix,start in [("meta","2017-01-01"),("meta_main","2022-01-01")]:
        subprocess.run([str(R/"runtime_layer/tmp/selection_port.exe"),str(J),start,"2026-11-27",prefix,str(OUT/"choices.txt")],check=True)


def benchmarks(dates):
    index=pd.read_parquet(OUT/"index.parquet").reindex(pd.to_datetime(dates))
    curve=index.close/index.open.iloc[0]*100000
    result=[]
    for k,nav in [("cash",np.full(len(dates),100000.)),("csi300_price",curve.to_numpy())]:
        result.append(pd.DataFrame(dict(date=dates,policy=k,nav=nav,cash=nav if k=="cash" else 0.,
                               positions=0 if k=="cash" else 1,buys=0,sells=0,fees=0.,turnover=0.,blocked=0)))
    return pd.concat(result,ignore_index=True)


def evaluate():
    periods=[];annu=[];roll=[];regimes=[]
    calendar=pd.read_csv(OUT/"sessions.txt",sep=" ",header=None,names=["date","q","market_on","wk"])
    climate=calendar.set_index("date").market_on
    length=(pd.Timestamp("2026-11-27")-pd.Timestamp("2021-12-31")).days/365.2425
    for prefix in ["early","main","continuous","meta","meta_main"]:
        raw=pd.read_csv(OUT/f"{prefix}_curve.csv")
        dates=raw.date.unique()
        df=pd.concat([raw,benchmarks(dates)],ignore_index=True)
        first=dates[0]
        if prefix=="early":windows=[("2014–2021",first,dates[-1],8)]
        elif prefix in ("main","meta_main"):windows=[("2022–2025",first,"2025-12-31",4),("2026YTD","2026-01-01",dates[-1],None),
                       ("2022–2026YTD",first,dates[-1],length),("2023–2025","2023-01-01","2025-12-31",3),
                       ("trailing3","2023-11-28",dates[-1],3)]
        else:windows=[("all",first,dates[-1],(pd.Timestamp(dates[-1])-pd.Timestamp(first[:4]+"-01-01")).days/365.2425)]
        for k,g in df.groupby("policy"):
            assert g.date.is_monotonic_increasing and not g.date.duplicated().any()
            assert (g.nav>0).all() and g.cash.min()>-1e-6 and g.positions.max()<=5
            for label,a,b,y in windows:
                periods.append(dict(run=prefix,policy=k,period=label,**subset(g,a,b,y)))
            base=100000.;prod=1.
            for year,part in g.groupby(g.date.str[:4]):
                m=metric(part,base,None if year=="2026" else 1)
                annu.append(dict(run=prefix,policy=k,year=year,**m))
                prod*=1+m["total"];base=part.nav.iloc[-1]
            np.testing.assert_allclose(prod,g.nav.iloc[-1]/1e5,rtol=1e-11)
            if prefix in ("continuous","meta"):
                # All overlapping three-year windows ending at full month ends.
                dat=pd.DatetimeIndex(pd.to_datetime(g.date))
                ends=np.flatnonzero(dat[:-1].to_period("M")!=dat[1:].to_period("M"))
                nav=g.nav.to_numpy()
                for t in ends:
                    day=dat[t];cut=day-pd.DateOffset(years=3)
                    idx=dat.searchsorted(cut,side="right")-1
                    if idx<0:continue
                    path=nav[idx:t+1];ret=(path[-1]/path[0])**(1/3)-1;dd=max(1-path/np.maximum.accumulate(path))
                    roll.append((prefix,k,str(day.date()),ret,dd,ret>.2 and dd<=.15))
            if prefix in ("early","main"):
                daily=g.nav.to_numpy()/np.r_[100000.,g.nav.to_numpy()[:-1]]-1
                flags=climate.reindex(g.date).to_numpy()
                for regime in (0,1):
                    sel=flags==regime
                    regimes.append(dict(run=prefix,policy=k,market_on=regime,days=sel.sum(),
                         compound=np.prod(1+daily[sel])-1,annualized=np.prod(1+daily[sel])**(252/sel.sum())-1,
                         exposure=(1-g.cash/g.nav).to_numpy()[sel].mean()))
    pd.DataFrame(periods).to_csv(HERE/"account_results.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(annu).to_csv(OUT/"annual_all.csv",index=False)
    primary=[f"{r}/{s}/{o}/10" for r in RULES for s in SELECTORS for o in ("plain","risk","gate","weekly","combined")]
    primary+=["cash","csi300_price","strict","highest"]
    annual=pd.DataFrame(annu);annual[annual.policy.isin(primary)].to_csv(HERE/"annual_results.csv",index=False,encoding="utf-8-sig")
    rr=pd.DataFrame(roll,columns=["run","policy","end","cagr","mdd","passed"])
    rr.to_parquet(OUT/"rolling.parquet",index=False)
    rr.groupby(["run","policy"]).agg(windows=("passed","size"),passes=("passed","sum"),median_cagr=("cagr","median"),
        worst_mdd=("mdd","max"),best_cagr=("cagr","max")).reset_index().to_csv(HERE/"rolling_summary.csv",index=False,encoding="utf-8-sig")
    reg=pd.DataFrame(regimes);reg[reg.policy.isin(primary)].to_csv(HERE/"regimes.csv",index=False,encoding="utf-8-sig")
    saved=pd.DataFrame(periods)
    print(saved[saved.run.eq("main")&saved.period.eq("2022–2025")&saved.policy.isin(primary)].nlargest(8,"cagr")[["policy","cagr","mdd","exposure","buys"]].round(4).to_string(index=False))
    print("full-period passes",saved[saved.period.isin(["2014–2021","2022–2025"])&saved.passed.eq(True)].groupby("period").size().to_dict())


if __name__=="__main__":
    walk_forward()
    evaluate()
