"""Calendar alternative for the exact same holding duration, with actual exit day clocks."""
from timing_data import *


def candidates(P,t,e,side=1):
    return (P["valid"][t]!=0)&((P["flag"][e]&(BUY if side==1 else SELL))!=0)


def market_path(P,lo,stop,d,style,side,sub=None):
    """One eligible stock, one equal initial unit. A suspension carries the last close."""
    e=slice(lo+1,stop+1)
    f=slice(lo+d,stop+d)
    eligible=candidates(P,slice(lo,stop),e,side)
    valid=eligible&(P["barrier"][e]==P["barrier"][f])
    end=P["open" if style else "close"][f]
    price=P["open"][e]
    total=np.zeros(valid.shape,float)
    np.divide(end,price,out=total,where=valid)
    n=valid.sum(1)
    avg=profit(side,safe(total.sum(1),n))
    if sub is None:
        return avg,n
    num=valid[:,sub].sum(axis=0)
    own=profit(side,safe(total[:,sub].sum(axis=0),num))
    return avg,n,own,num


def collect(q):
    own=[];alljobs=[];limits=[]
    for p in DATES:
        d=tape(p,0)
        d=d[d.net.notna()].copy()
        d["period"]=p
        d["year"]=q.years[d.signal]
        own.append(d[["period","id","signal","year","s","side","offset","clock"]])
    own=pd.concat(own,ignore_index=True)
    assert (own.offset>=1).all()
    return own


def reference(q,P):
    # Reuse each year's compact section for any opening/closing schedule seen that year.
    own=collect(q)
    clock=calendar(q)
    for side in SIDES:
        for d in HORIZONS:
            clock[f"m_{side}_{d}"]=np.nan
            clock[f"n_{side}_{d}"]=0
    frames=[]
    timer=time.monotonic()
    for year in np.unique(q.years):
        days=np.flatnonzero(q.years==year);lo=days[0];hi=days[-1]+1
        required=own[own.year==year]
        keys={(int(s),int(d),int(ck)) for s,d,ck in required[["side","offset","clock"]].itertuples(index=False,name=None)}
        keys.update((s,h,0) for s in SIDES for h in HORIZONS)
        end=min(q.T,hi+max(k[1] for k in keys))
        window={k:np.ascontiguousarray(P[k][lo:end]) for k in ["valid","flag","barrier","open","close"]}
        g=dict(tuple(required.groupby(["side","offset","clock"])))
        for s,d,ck in sorted(keys):
            count=min(hi,q.T-d)-lo
            if count<=0:continue
            group=g.get((s,d,ck))
            used=group.s.unique() if group is not None else np.empty(0,dtype=int)
            avg,n,obs,num=market_path(window,0,count,d,ck,s,used)
            if ck==0 and d in HORIZONS:
                clock.loc[np.arange(lo,lo+count),f"m_{s}_{d}"]=avg
                clock.loc[np.arange(lo,lo+count),f"n_{s}_{d}"]=n
            if group is None:continue
            mapped=pd.Index(used)
            for p,frame in group.groupby("period"):
                low,high=q.span(p)
                left=max(lo,low);right=min(hi,high-d)
                assert left<right
                cut=avg[left-lo:right-lo]
                ix=mapped.get_indexer(frame.s)
                if left!=lo or right-lo!=count:
                    alt,nn,stock,ss=market_path(window,left-lo,right-lo,d,ck,s,used)
                    np.testing.assert_allclose(cut,alt,atol=1e-12,equal_nan=True)
                else:stock=obs;ss=num
                mean=np.nanmean(cut)
                valid=np.isfinite(cut)
                within=frame.signal.to_numpy()-lo
                assert ((within>=left-lo)&(within<right-lo)).all()
                out=frame.copy()
                out["normal"]=mean;out["normal_days"]=valid.sum()
                out["market"]=avg[within]
                out["names"]=n[within]
                out["own_clock"]=stock[ix];out["own_days"]=ss[ix]
                frames.append(out)
        if year%3==0:print("calendar",year,len(keys),round(time.monotonic()-timer,1),flush=True)
    a=pd.concat(frames,ignore_index=True).sort_values(["period","id"])
    assert not a.duplicated(["period","id"]).any() and len(a)==len(own)
    assert np.isfinite(a.market).all()
    save(clock,"market_daily")
    a.to_parquet(OUT/"reference.parquet",index=False)
    print("matching",len(a),round(time.monotonic()-timer,1),flush=True)


if __name__=="__main__":reference(Study(),panel())
