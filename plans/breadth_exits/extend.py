"""Allow 5 to 40 extra days, comparing only identical dates with mature observations.

This is a sensitivity test: do not add new entries, and never substitute long-horizon
entry dates for the original 20-day entry cohorts.
"""
from tape import np,pd,H,OUT,Market,COST,drawdown
from evaluate import Ledger
from engine import executable,dates

METHODS=("hold20","open21","all","winners","losers","up10","reclaim","below","recovering",
         "win_trail","risk_trail","ema_trail")


def event(m,t,ids,base,h,method):
    raw=m.bar[t+1:t+h+1,ids]
    prices=np.where(raw[0]["o"]>0,raw[0]["o"],1.)
    n=len(ids)
    p=base.copy()
    curve=np.tile(p[-1],(h,1))
    curve[:H]=p
    if method=="hold20":
        return curve,np.full(n,H)
    ch=raw["c"]/prices
    available=raw["op"]>0
    marked=base[-1]
    # Apply only states known at day-20 close. Inactive or stale holdings aren't extended.
    d=raw[H-1]["d"]
    live=executable(m,t+1)[ids]
    known=live&available[H-1]&np.isfinite(d)
    keep={
        "open21":np.zeros(n,bool),
        "all":live,
        "winners":known&(marked>0),
        "losers":known&(marked<=0),
        "up10":known&(marked>.1),
        "reclaim":known&(d>=0),
        "below":known&(d<0),
        "recovering":known&(marked<=0)&(marked>base[14]),
        "win_trail":known&(marked>0),
        "risk_trail":known,
        "ema_trail":known&(d>=0)
    }[method]
    pending=live&~keep
    stop=(1+marked)/COST
    out=np.full(n,h)
    last=stop.copy()
    for i in range(H,h):
        q=raw[i]
        # Successive closes are used for trailing, always execute at the next open.
        ok=live&available[i]&~q["blocked"].astype(bool)
        lower=np.where(m.star[ids]|(m.gem[ids]&(m.days[t+i+1]>="2020-08-24")),.20,.10)
        limit=np.floor(100*q["op"]/(1.+q["gap"])*(1-lower)+.5000001)/100
        sold=pending&ok&(q["op"]>limit+1e-7)
        last[sold]=q["o"][sold]/prices[sold]
        live[sold]=False;pending[sold]=False
        out[sold]=i+1
        last[ok&live]=ch[i,ok&live]
        quarantine=live&q["blocked"].astype(bool)
        last[quarantine]=0;live[quarantine]=False
        curve[i]=last*COST-1.
        stop=np.maximum(last,stop)
        if method in ("risk_trail","win_trail"):
            pending|=live&ok&(last<=.92*stop)
        if method=="ema_trail":pending|=live&ok&(q["d"]<0)
    return curve,out


def run():
    s=Ledger();m=Market()
    rows=[]
    for period in ("full","old","recent"):
        left,end=dates(m,period)
        for h in [25,30,40,60]:
            ready=left
            for e in s.events[s.events["is_"+period]].itertuples():
                t=e.t
                if t+h>=end:continue
                retain=t>=ready
                if retain:ready=t+h
                which=s.e==e.event
                ids=s.t["s"][which]
                path=s.reference.path[:,which]
                live=s.active[which]
                for method in METHODS:
                    curve,exit_day=event(m,t,ids,path,h,method)
                    v=curve.mean(1)
                    assert np.allclose(path,curve[:20])
                    delta=curve[-1]-path[-1]
                    rows.append(dict(period=period,h=h,event=e.event,date=e.date,disjoint=retain,
                        rule=method,ret=v[-1],delta=delta.mean(),dd=drawdown(1+v),
                        risk_delta=drawdown(1+v)-drawdown(1+v[:20]),worst=min(v.min(),0),
                        win=(curve[-1,live]>0).mean(),profit=int(v[-1]>0),better=int(delta.mean()>1e-7),
                        days=exit_day[live].mean(),extra_equivalent=((exit_day[live]-20)/20).mean()))
    x=pd.DataFrame(rows)
    x.to_csv(OUT/"long_events.csv",index=False)
    tables=[]
    for sample,z in [("matched",x),("spaced",x[x.disjoint])]:
        g=z.groupby(["period","h","rule"])
        a=g["ret delta dd risk_delta win profit better days extra_equivalent".split()].mean()
        a["events"]=g.size()
        a["maxdd"]=g.dd.max()
        a["breach"]=g.dd.apply(lambda v:(v>.15).sum())
        a["trough"]=g.worst.min()
        a["worst"]=g.ret.min()
        a["median_delta"]=g.delta.median()
        a["omit_best"]=(g.delta.sum()-g.delta.max())/(g.size()-1)
        tables.append(a.reset_index().assign(sample=sample))
    pd.concat(tables).to_csv(OUT/"extensions.csv",index=False)


if __name__=="__main__":run()
