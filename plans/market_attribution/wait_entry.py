"""Compare buying the same basket immediately versus waiting for an observable breadth recovery."""
from market_gates import *
from rank_check import pool


def find_confirmed(t,limit,up,later=False):
    for lag in range(1 if later else 0,limit+1):
        if up[t+lag]:return t+lag
    return -1


def mark(P,t,dates,s,h=20):
    n=len(s)
    end=t+h
    curve=np.zeros((n,h))
    if dates<0:return curve,0
    e=dates+1
    ok=(P["flag"][e,s]&BUY)>0
    eligible=s[ok]
    if len(eligible):
        r=np.arange(e,end+1)
        v=P["close"][r[:,None],eligible].T
        valid=P["barrier"][r[:,None],eligible].T==P["barrier"][e,eligible,None]
        idx=np.maximum.accumulate(np.where(valid,np.arange(len(r)),0),axis=1)
        observed=v[np.arange(len(v))[:,None],idx]
        curve[ok,e-t-1:]=profit(1,observed/P["open"][e,eligible,None])
    return curve,int(ok.sum())


def compare_days(q,x,P,p,states):
    lo,hi=q.span(p)
    attempts,_=pool(q,x,p,1)
    universe=x.tab()
    universe=universe[(universe.side==1)&(universe.t>=lo)&(universe.t<hi-20)]
    rows=[]
    for scope,daily in [("trades",attempts[attempts.signal<hi-20]),("prompts",universe.rename(columns={"t":"signal"}))]:
        for t,group in daily.groupby("signal"):
            t=int(t)
            ss=group.s.to_numpy()
            source=x.tier[group.id.to_numpy()] if scope=="trades" else group.tier.to_numpy()
            base,nb=mark(P,t,t,ss)
            for days in [1,3,5]:
                for mode in ["repair","later","fixed"]:
                    if mode=="fixed":buy=t+days
                    else:buy=find_confirmed(t,days,states["improve"],mode=="later")
                    if buy==t:after,nf=base,nb
                    else:after,nf=mark(P,t,buy,ss)
                    cost=after[:,-1]-base[:,-1]
                    rows.append(dict(period=p,scope=scope,t=t,date=q.days[t],deadline=days,mode=mode,
                         weak80=states["weak80"][t],dual=states["dual"][t],original=(source==0).sum(),
                         entered=buy>=0,entry_lag=buy-t if buy>=0 else np.nan,n=len(ss),fill=nf,base_fill=nb,
                         base=base[:,-1].mean(),wait=after[:,-1].mean(),diff=cost.mean(),
                         bottom=base.mean(axis=0).min(),delayed_bottom=after.mean(axis=0).min(),
                         base_down=(base[:,-1]<=-.10).mean(),wait_down=(after[:,-1]<=-.10).mean(),
                         prev_risk=(base.min(1)<=-.20).mean(),wait_risk=(after.min(1)<=-.20).mean(),
                         improved=(cost>1.e-12).sum(),worse=(cost< -1.e-12).sum(),
                         base_miss=base[:,-1][after[:,-1]==0].sum()))
    return rows


def run():
    q,x=inputs();P=panel();states=definitions(read("market_daily"))
    book=[]
    for p in DATES:
        book+=compare_days(q,x,P,p,states)
        print(p,len(book),flush=True)
    result=[];all_=pd.DataFrame(book);save(all_,"delay_by_date")
    for (p,scope,mode,days),data in all_.groupby(["period","scope","mode","deadline"]):
        lo,hi=q.span(p)
        for key,rows in [("all",data),("weak80",data[data.weak80]),("not80",data[~data.weak80]),
                      ("dual",data[data.dual]),("weakening",data[~states["improve"][data.t]])]:
            if not len(rows):continue
            wt=rows.n.to_numpy()
            diff=rows.set_index("t")["diff"].reindex(np.arange(lo,hi-20)).to_numpy()
            stats=hac(diff,40)
            if p=="test":stats.update(blocks(diff))
            result.append(dict(period=p,scope=scope,mode=mode,deadline=days,condition=key,**stats,
                 n=wt.sum(),entry_days=rows.entered.sum(),same_date=(rows.entry_lag==0).sum(),
                 missed=(~rows.entered).sum(),win=(rows["diff"]>1e-12).sum(),
                 baseline=rows.base.mean(),waited=rows.wait.mean(),fill=rows["fill"].sum(),
                 entered_only=rows["diff"][rows.entered].mean(),
                 baseline_per=np.average(rows.base,weights=wt),wait_per=np.average(rows.wait,weights=wt),
                 stock_delta=np.average(rows["diff"],weights=wt),base_bottom=rows.bottom.mean(),
                 wait_bottom=rows.delayed_bottom.mean(),risk_before=rows.prev_risk.mean(),risk_after=rows.wait_risk.mean()))
    r=pd.DataFrame(result);save(r,"delay")
    print(r.query("period=='test' and scope=='trades' and condition=='all'")[
        "mode deadline days entry_days same_date missed baseline waited diff lo hi stock_delta base_bottom wait_bottom".split()].round(4).to_string(index=False))


if __name__=="__main__":run()
