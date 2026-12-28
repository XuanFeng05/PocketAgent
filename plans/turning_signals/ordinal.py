"""First vs second vs last. Number known when a signal arrives, final count only in hindsight."""
from turns import *
from pairing import load_sets,combined,bounds,PERIODS
from direction import forward,forward_stats,isolated
from realtime import replay
from landmarks import Frame


def number(z,d,T):
    a,b=bounds(z,d,T)
    counts=b-a+1
    rank=np.arange(len(z))-np.repeat(a,counts)+1
    return rank,np.repeat(counts,counts)


def minimum(pair,T,n):
    z,d=combined(*pair)
    rank,_=number(z,d,T)
    return tuple(z[(d==s)&(rank>=n)] for s in (1,-1))


def timings(q,period,pair):
    z,d=combined(*(q.restrict(a,period) for a in pair))
    a,b=bounds(z,d,q.T)
    after=np.r_[z[a[1:]]//q.T==z[a[:-1]]//q.T,False]
    before=np.r_[False,after[:-1]]
    rows=[]
    for side in (1,-1):
        base=(d[a]==side)&after&before
        for scope,eligible in (("two",b==a+1),("repeat",b>a),("three",b==a+2),("more",b>=a+3)):
            use=base&eligible
            first=z[a[use]];last=z[b[use]]
            clear=q.traded(first,side)&q.traded(last,side)
            # A change of adjustment segment makes even two legal opening prints incomparable.
            for k in np.flatnonzero(clear):
                if (q.flat["flag"][first[k]+2:last[k]+2]&BLOCK).any():clear[k]=False
            left=first[clear];right=last[clear]
            gain=-side*(q.flat["op"][right+1]/q.flat["op"][left+1]-1.)
            if not len(gain):continue
            rows.append(dict(period=period,side=side,scope=scope,n=len(gain),denom=len(first),
                better=(gain>1.e-8).mean(),lower=(gain< -1.e-8).mean(),unchanged=(abs(gain)<=1.e-8).mean(),
                mean=gain.mean(),median=np.median(gain),days=np.median(right-left),
                p10=np.quantile(gain,.10),p90=np.quantile(gain,.90)))
    return rows


def main():
    q=Study();pair=load_sets(True,longer=True)["balanced"]
    barrier=isolated(q)
    moves=[];events=[];live=[];start=time.monotonic()
    for period in ["test","early","late","full","old","middle","recent"]:
        moves+=timings(q,period,pair)
        subset=tuple(q.restrict(a,period) for a in pair)
        z,d=combined(*subset)
        rank,count=number(z,d,q.T)
        for side in (1,-1):
            scope=d==side
            f=Frame(q,period,side)
            cohorts={str(k):rank==k for k in (1,2,3,4,5)}
            cohorts.update({"six_plus":rank>=6,"all":rank>=1,"last":rank==count,
                       "first_of_two":(rank==1)&(count==2),"last_of_two":(rank==2)&(count==2)})
            for label,take in cohorts.items():
                ids=z[scope&take]
                near=f.subset(ids)
                precision=(f.match(near)>=0).mean() if len(near) else np.nan
                for n in (5,10,20,60):
                    a,counts=forward(q,barrier,ids,side,n,q.span(period)[1])
                    if len(a):
                        events.append(dict(side=side,period=period,order=label,horizon=n,
                              local=precision,**counts,**forward_stats(a)))
        # Both legs use the same qualifying direction clock. Keep later unfilled retries.
        if period in ("test","full","early","late","old"):
            for depth in [2,3,4,5]:
                t=minimum(subset,q.T,depth)
                for case in (["limits","live"] if depth==2 else ["limits"]):
                    live.extend(replay(q,t,period,"from"+str(depth),case))
        save(pd.DataFrame(events),"orders");save(pd.DataFrame(moves),"second");save(pd.DataFrame(live),"online_rank")
        print(period,round(time.monotonic()-start,2),flush=True)
    print(pd.DataFrame(moves).query("period=='test' and scope in ['two','repeat']").round(4).to_string(index=False))
    print(pd.DataFrame(live).query("period=='test' and scope=='priced'")[
        "side rule method n win net median med_days per_date".split()].round(4).to_string(index=False))


if __name__=="__main__":main()
