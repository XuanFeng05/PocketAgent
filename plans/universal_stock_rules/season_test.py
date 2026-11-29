"""Event-year placebo study: compare the same number of tradable market sessions in the same year."""
import numpy as np
import pandas as pd
from market import OUT,HERE,loadpan
from old_data import HIST,load


def study(old,clock,archive=None):
    folder=(archive or HIST) if old else OUT
    names,dates,p=load(folder) if old else loadpan("all")
    file=folder/("pair_days.txt" if clock=="post10" else "holiday.txt")
    event=pd.read_csv(file,sep=" ")["ten" if clock=="post10" else "spring_post"].to_numpy()
    n,nt=p["close"].shape
    ready=np.full(n,nt);next_quote=np.zeros((n,nt),dtype=np.float32);value=np.zeros(n)
    for j in range(n):
        obs=np.flatnonzero(p["volume"][j]>0)
        if len(obs)>=100:ready[j]=obs[99]
        if len(obs):value[j]=p["close"][j,obs[-1]]
    for t in range(nt-1,-1,-1):
        valid=p["volume"][:,t]>0;value[valid]=p["open"][valid,t]
        value[p["flags"][:,t]==2]=0
        next_quote[:,t]=value
    def diagnostic(t,stop):
        sel=(ready<t)&(p["volume"][:,t]>0)
        r=next_quote[sel,stop]/p["open"][sel,t]*.999/1.001-1
        return len(r),np.median(r),np.mean(r>1e-10),np.mean(r)
    rows=[]
    for y in range(1997 if archive else 2004 if old else 2014,2004 if archive else 2014 if old else 2027):
        used=np.flatnonzero(dates.year==y);buy=np.flatnonzero((dates.year==y)&(event==1))[0]
        sell=np.flatnonzero((dates.year==y)&(event==-1))[0];length=sell-buy
        for t in used:
            if t+length>used[-1] or (t!=buy and abs(t-buy)<21):continue
            n0,median,win,mean=diagnostic(t,t+length)
            rows.append((clock,y,str(dates[t].date()),t==buy,length,n0,median,win,mean))
    return rows


def main():
    data=[]
    for clock in ("spring_post","post10"):
        data+=study(True,clock,OUT/"reserved")+study(True,clock)+study(False,clock)
    d=pd.DataFrame(data,columns=["rule","year","entry","spring","sessions","n","median","positive","mean"])
    d.to_parquet(OUT/"all_placebo_windows.parquet",index=False)
    rows=[];rank=[]
    for (clock,y),g in d.groupby(["rule","year"]):
        actual=g[g.spring].iloc[0];controls=g[~g.spring]
        rank.append(dict(rule=clock,year=y,**{k:actual[k] for k in ["entry","sessions","n","median","positive"]},
                         placebo_median=controls["median"].median(),percentile=(controls["median"]<=actual["median"]).mean()))
    for (clock,frame) in d.groupby("rule"):
      for label,low,high in [("reserved",1997,2003),("old",2004,2013),("early",2014,2021),("main",2022,2025),("through_2025",1997,2025),("extension",2026,2026)]:
        sub=frame[frame.year.between(low,high)];rng=np.random.default_rng(2290);sim=np.zeros(20000)
        observed=sub[sub.spring]["median"].mean()
        for _,g in sub[~sub.spring].groupby("year"):
            sim+=rng.choice(g["median"],size=20000)
        sim/=high-low+1
        rows.append(dict(rule=clock,period=label,years=high-low+1,observed=observed,placebo_median=np.median(sim),low=np.quantile(sim,.025),
                         high=np.quantile(sim,.975),upper_tail=(1+sum(sim>=observed))/(1+len(sim))))
    pd.DataFrame(rank).to_csv(HERE/"holiday_events.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(rows).to_csv(HERE/"placebo.csv",index=False,encoding="utf-8-sig")
    print(pd.DataFrame(rows).round(4).to_string(index=False))


if __name__=="__main__":main()
