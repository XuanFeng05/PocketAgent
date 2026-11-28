"""Passive 5/20-name controls for the very same quarterly entry lists."""
import numpy as np
import pandas as pd

from data import HERE,OUT,RULES,loadpan
from formation import SELECTORS,RANDOM,schedules
from evaluate import subset
from research_layer.technical_portfolio import _rebalance


def main():
    sy,dates,pan=loadpan("all");schedule=schedules(sy)
    codes=pd.read_csv(OUT/"sessions.txt",sep=" ",header=None).iloc[:,1].to_numpy()
    policies=[(r,s,n) for r in range(6) for s in (*SELECTORS,*RANDOM)
              if r==0 or s=="past_rule" for n in [5,20]]
    metrics=[];ledgers=[]
    for label,start,end in [("early","2014","2021-12-31"),("main","2022","2026-11-27")]:
        ids=np.flatnonzero((dates>=start)&(dates<=end))
        for rule,sel,n in policies:
            h=np.array([],dtype=int);units=np.array([]);cash=1e5;rows=[];lastq=None
            last=np.zeros(len(sy))
            for i in ids:
                q=codes[i];fills=[];turn=blocked=0
                if q!=lastq:
                    target=schedule[q][rule][sel][:n];allids=np.union1d(target,h)
                    u=np.zeros(len(allids));u[np.searchsorted(allids,h)]=units
                    ok=pan["volume"][allids,i]>0
                    mark=np.where(ok,pan["open"][allids,i],last[allids]);mark[pan["flags"][allids,i]==2]=0
                    weights={sy[j]:1/n for j in target}
                    cash,fills,record=_rebalance(str(dates[i].date()),str(dates[q].date()),weights,sy[allids],
                             mark,ok,u,cash,.001,[None]*len(u))
                    keep=u>0;h=allids[keep];units=u[keep];lastq=q;turn=record["turnover"];blocked=len(record["blocked"])
                ok=pan["volume"][h,i]>0
                last[h[ok]]=pan["close"][h[ok],i];last[h[pan["flags"][h,i]==2]]=0
                value=units@last[h];rows.append((str(dates[i].date()),cash+value,cash,sum(x["side"]=="buy" for x in fills),
                        sum(x["side"]=="sell" for x in fills),turn,sum(x["fee"] for x in fills),blocked))
            df=pd.DataFrame(rows,columns=["date","nav","cash","buys","sells","turnover","fees","blocked"])
            df["selector"]=sel;df["rule"]=RULES[rule] if sel=="past_rule" else "common";df["slots"]=n;df["run"]=label
            ledgers.append(df)
            periods=[("2014–2021",start,end,8)] if label=="early" else [("2022–2025",start,"2025-12-31",4),("2026YTD","2026",end,None)]
            for period,a,b,length in periods:
                m=subset(df,a,b,length);metrics.append(dict(run=label,period=period,selector=sel,slots=n,rule=df.rule.iloc[0],**m))
    result=pd.DataFrame(metrics);result.to_csv(HERE/"passive_comparison.csv",index=False,encoding="utf-8-sig")
    pd.concat(ledgers,ignore_index=True).to_parquet(OUT/"passive_curves.parquet",index=False)
    print(result[result.period.eq("2022–2025")&result.selector.eq("low_vol")][["slots","cagr","mdd","total","exposure"]].round(4).to_string(index=False))


if __name__=="__main__":main()
