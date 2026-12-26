"""Follow-up on the eye-catching five consecutive day result. Not a replacement for the frozen rule."""
from archive import OUT,HORIZONS,np,pd,Market
from engine import dates
from market import market
from panels import load
from resilience import spacing
from risk import horizon,drawdown
from dense import picks
from session_limits import guard
from functools import lru_cache


def lengths(f,b,a):
    mask=(f.b.to_numpy()>=b)&(f.a.to_numpy()>=a)
    run=np.zeros(len(mask),dtype=int)
    # True count using only previous market closes. Continue history before subperiod start.
    for i,ok in enumerate(mask):
        run[i]=1+(run[i-1] if i else 0) if ok else 0
    return run


def main():
    m=Market();f=market(m)
    result=[];examples=[];paired=[];sens=[]
    @lru_cache(700)
    def detail(t,h):
        z=picks(m,t)["discount_q"]
        curve,_,_=horizon(m,t,h)
        if not z.any():return 0.,0.
        val=curve[:,z].mean(1)
        return min(0,val.min()),drawdown(1+val)
    for h in HORIZONS:
        for period in ("full","recent","old"):
            guard()
            first,end=dates(m,period)
            data=load(h,period=="old")
            s=data[data.group=="discount_q"].set_index("t")
            market_marks=data[data.group=="market"].set_index("t").carry
            seq=lengths(f,.2,.10)
            for k in range(1,11):
                ts=spacing(np.flatnonzero(seq>=k),first,end,h)
                if not len(ts):continue
                v=s.loc[ts]
                risk=np.asarray([detail(int(t),h) for t in ts])
                for (t,x),(mae,dd) in zip(v.iterrows(),risk):
                    examples.append(dict(period=period,h=h,k=k,t=t,date=m.days[t],run=seq[t],
                        names=x.n,filled=x.filled,observed=x.marked,ret=x.ret,wins=x.wins,edge=x.edge,
                        market=x.market,carry=x.carry,writeoff=x.writeoff,low=mae,dd=dd,
                        year=m.dates[t].year))
                rest=v.loc[~np.isin(m.dates[ts].year,[2015,2024])]
                result.append(dict(period=period,h=h,k=k,events=len(v),valid=v.ret.count(),
                    cond=v.ret.mean(),wins=v.wins.mean(),market=v.market.mean(),relative=v.edge.mean(),
                    mean=v.carry.mean(),hit=(v.carry>0).mean(),median=v.carry.median(),worst=v.carry.min(),
                    min_path=risk[:,0].min(),dd=risk[:,1].max(),peer=v.peeredge.mean(),writeoff=v.writeoff.mean(),
                    ex_2015_2024=rest.carry.mean(),remaining=len(rest),
                    leave_best=(v.carry.sum()-v.carry.max())/(len(v)-1) if len(v)>1 else np.nan))
            if h!=20:continue
            # Same initial opportunities, from immediate to persistent. Count non-triggered
            # names as idle. Outcomes all use the same 20-session holding length.
            ts=spacing(np.flatnonzero(seq>0),first,end-9,h,gap=h+9)
            for k in range(1,11):
                follow=ts+k-1
                accept=seq[follow]>=k
                z=s.loc[follow[accept]]
                base=s.loc[ts]
                prior=base.carry.to_numpy()
                after=np.zeros(len(ts));after[accept]=z.carry
                paired.append(dict(period=period,k=k,events=len(ts),trades=accept.sum(),
                    immediate=prior.mean(),wait=after.mean(),difference=(after-prior).mean(),
                    same_dates_now=prior[accept].mean() if accept.any() else np.nan,
                    same_dates_wait=z.carry.mean(),skipped=prior[~accept].mean() if (~accept).any() else np.nan,
                    worst=after.min(),positive=(after>0).mean()))
            for b in [.15,.175,.20,.225,.25]:
                for a in [.05,.075,.10,.125,.15]:
                    seq=lengths(f,b,a)
                    for k in (1,2,3,4,5,6,7,8):
                        ts=spacing(np.flatnonzero(seq>=k),first,end,h)
                        if not len(ts):continue
                        v=s.loc[ts]
                        z=market_marks.loc[ts]
                        sens.append(dict(period=period,k=k,b=b,a=a,n=len(ts),years=m.dates[ts].year.nunique(),
                            ret=v.carry.mean(),market=z.mean(),edge=(v.carry-z).mean(),
                            lowest=v.carry.min(),beat=(v.carry>z).mean()))
            print(period,h,flush=True)
        load.cache_clear()
    for part,x in [("streak",result),("streak_examples",examples),("streak_paired",paired),
                   ("streak_neighbors",sens)]:
        pd.DataFrame(x).to_csv(OUT/(part+".csv"),index=False)


if __name__=="__main__":main()
