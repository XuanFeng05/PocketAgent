"""Repeat the exact registered linear model on five different technical entry/exit definitions."""
from concurrent.futures import ThreadPoolExecutor
import subprocess
import numpy as np
import pandas as pd
from events import FEATURES,HERE,OUT,PRIOR,J,R,loadpan,make
from data import RULES
from models import fit
from assess import SPANS
from evaluate import subset


def run(rule_id):
    rule=RULES[rule_id];names,dates,_=loadpan("all")
    if rule_id==2:
        d=pd.read_parquet(OUT/"events.parquet");d=d[d["rank"]<=20].copy()
    else:d=make(rule_id,20,f"{rule}_events.parquet")
    assert d[FEATURES].notna().all().all()
    scores=d[d.year>=2017].copy();details=[]
    for year in sorted(scores.year.unique()):
        cutoff=dates.searchsorted(f"{year}-01-01")
        train=d[d.exit.between(0,cutoff-1)&(d.t<cutoff)]
        beta,mu,sd=fit(train,True)
        selected=scores.year==year
        scores.loc[selected,"score"]=(scores.loc[selected,FEATURES].to_numpy()-mu)/sd@beta
        details.append(dict(rule=rule,year=year,train=len(train),closed_through=str(dates[train.exit.max()].date())))
    orders=OUT/f"{rule}_transfer_orders.txt"
    with orders.open("w") as f:
        for t,g in scores.groupby("t"):
            base=g.sort_values("rank");ridge=g.sort_values(["score","rank"],ascending=[False,True])
            for name,data in [("baseline",base),("ridge20",ridge)]:
                print(t,name,len(data),*data.j,file=f)
    rows=[];mon=[]
    for stage,start in [("continuous","2017-01-01"),("main","2022-01-01")]:
        tag=f"transfer_{rule}_{stage}"
        subprocess.run([str(R/"runtime_layer/tmp/rank_ml.exe"),str(J),start,"2026-11-27",tag,str(orders),str(rule_id)],check=True)
        curve=pd.read_csv(OUT/f"{tag}_curve.csv")
        if rule_id==2:
            original=pd.read_csv(OUT/f"{stage}_curve.csv");keys=["date","policy"]
            pd.testing.assert_frame_equal(curve.sort_values(keys).reset_index(drop=True),
                original[original.policy.isin(curve.policy.unique())].sort_values(keys).reset_index(drop=True),check_exact=True)
        if stage=="main":
            original=pd.read_csv(PRIOR/"main_curve.csv");ref=original[original.policy==rule+"/low_vol/weekly/10"]
            base=curve[curve.policy=="baseline/weekly/10"]
            pd.testing.assert_frame_equal(base.drop(columns="policy").reset_index(drop=True),ref.drop(columns="policy").reset_index(drop=True),check_exact=True)
            g=curve[curve.policy.isin(["baseline/weekly/10","ridge20/weekly/10"])&curve.date.le("2025-12-31")]
            piv=g.pivot(index="date",columns="policy",values="nav");daily=np.log(piv/piv.shift(1).fillna(100000))
            monthly=daily.groupby(pd.to_datetime(daily.index).to_period("M")).sum()
            mon=(monthly.iloc[:,1]-monthly.iloc[:,0]).to_numpy()
        for policy,g in curve.groupby("policy"):
            for period in (["early","continuous"] if stage=="continuous" else ["main","extension"]):
                rows.append(dict(rule=rule,policy=policy,period=period,**subset(g,*SPANS[period])))
    return rows,mon,details


def main():
    with ThreadPoolExecutor(max_workers=2) as ex:results=list(ex.map(run,range(6)))
    data=pd.DataFrame([row for rows,_,_ in results for row in rows])
    data.to_csv(HERE/"transfer_accounts.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame([row for _,_,details in results for row in details]).to_csv(HERE/"transfer_training.csv",index=False,encoding="utf-8-sig")
    tests=[]
    for rule,(_,d,_) in zip(RULES,results):
        n=len(d);rng=np.random.default_rng(2290)
        idx=(rng.integers(0,n,(20000,(n+2)//3,1))+np.arange(3))%n
        samples=d[idx.reshape(20000,-1)[:,:n]].mean(axis=1)
        p=(1+np.sum(abs(samples-d.mean())>=abs(d.mean())))/(len(samples)+1)
        low,high=np.quantile(np.expm1(12*samples),[.025,.975])
        tests.append(dict(rule=rule,months=n,annual_relative=np.expm1(12*d.mean()),low=low,high=high,p=p))
    a=pd.DataFrame(tests);ix=a.p.argsort().to_numpy()
    a.loc[ix,"holm_p"]=np.minimum(1,np.maximum.accumulate(a.p.to_numpy()[ix]*np.arange(len(ix),0,-1)))
    a.to_csv(HERE/"transfer_tests.csv",index=False,encoding="utf-8-sig")
    print(data[(data.period=="main")&data.policy.isin(["ridge20/weekly/10","baseline/weekly/10"])][["rule","policy","cagr","mdd"]].round(4).to_string(index=False))


if __name__=="__main__":main()
