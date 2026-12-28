"""One point per directional run: both sides of a turn use the same print."""
from turns import *
from landmarks import Frame

BASELINE=("original","equal","focus","wide")
NAMES={"original":"原始信号","equal":"早期同额","focus":"适中频率","wide":"高覆盖",
       "plus":"原信号＋短期补报","cap3":"每段限三条","extra":"仅短期补报",
       "watch":"延长观察","balanced":"有条件延长","watch_only":"仅延长观察的新增提示",
       "balanced_only":"仅有条件延长的新增提示"}
PERIODS=["early","test","full","middle","late","recent","old"]


def load_sets(added=False,include_extra=False,longer=False):
    with np.load(OUT/"events.npz") as src:
        sets={k:(src["buy_"+k],src["sell_"+k]) for k in BASELINE}
    if added:
        from repeat_windows import load_more
        sets.update(load_more())
        if not include_extra:del sets["extra"]
    if longer:
        from long_watch import load_watch
        sets.update(load_watch(include_extra))
    return sets


def combined(buy,sell):
    z=np.concatenate([buy,sell])
    d=np.repeat(np.array([1,-1],dtype="i1"),[len(buy),len(sell)])
    order=np.argsort(z,kind="stable")
    z=z[order]
    if len(z)>1:assert np.all(z[1:]>z[:-1])
    return z,d[order]


def bounds(z,d,T,split=None):
    if len(z)==0:return np.empty(0,int),np.empty(0,int)
    change=(z[1:]//T!=z[:-1]//T)|(d[1:]!=d[:-1])
    if split is not None:change|=np.diff(z)>split
    starts=np.r_[0,1+np.flatnonzero(change)]
    ends=np.r_[starts[1:]-1,len(z)-1]
    return starts,ends


def silence(z,d,T,n,hi):
    """A live confirmation occurs at close t+n, only if t+1 through t+n were quiet."""
    if not n or not len(z):return z,d
    ok=np.r_[(np.diff(z)>n)|(z[1:]//T!=z[:-1]//T),True]&(z%T+n<hi)
    return z[ok]+n,d[ok]


def group_points(q,z,d,last=True):
    i,j=bounds(z,d,q.T)
    use=j if last else i
    next_=np.r_[z[j[1:]]//q.T==z[j[:-1]]//q.T,False][:len(i)]
    prev=np.r_[False,next_[:-1]][:len(i)]
    ok_price=z[use]%q.T+1<q.T
    prices=np.minimum(z[use]+1,len(q.flat)-1)
    action=np.where(d[use]==1,BUY,SELL)
    good=ok_price&((q.flat["flag"][prices]&action)!=0)
    elapsed=np.where(next_,z[np.minimum(j+1,len(z)-1)]-z[j],-1)
    return pd.DataFrame(dict(s=z[i]//q.T,side=d[use],first=z[i]%q.T,last=z[j]%q.T,
         count=j-i+1,t=z[use]%q.T,confirmed=next_,previous=prev,lag=elapsed,valid=good,
         price=np.where(good,q.flat["op"][prices],np.nan)))


def chain(q,z,d,period,kind,rule):
    lo,hi=q.span(period)
    nodes=group_points(q,z,d,kind=="last")
    nodes["valid"]&=(nodes.t+1<hi)
    nodes.loc[~nodes.valid,"price"]=np.nan
    v=nodes[nodes.confirmed].index.to_numpy()
    a=nodes.loc[v].reset_index(drop=True);b=nodes.loc[v+1].reset_index(drop=True)
    assert (a.s==b.s).all() and (a.side==-b.side).all()
    s=a.s.to_numpy();start=a.t.to_numpy()+1;stop=b.t.to_numpy()+1
    assert (start<stop).all()
    isolated=np.zeros(len(start),bool);jump=isolated.copy()
    # Adjacent spans tile the per-symbol time axis; no synthetic edge across a missed node.
    for i,r in enumerate(s):
        seq=q.bars["flag"][r,start[i]+1:min(hi,stop[i]+1)]
        isolated[i]=(seq&BLOCK).any()
        jump[i]=(seq&JUMP).any()
    good=(a.valid&b.valid).to_numpy()&~isolated
    ratio=(b.price/a.price).to_numpy()
    net=np.where(good,np.where(a.side==1,ratio*.999/1.001-1.,.999-1.001*ratio),np.nan)
    elapsed=stop-start
    return pd.DataFrame(dict(rule=rule,period=period,kind=kind,side=a.side,s=s,group_a=v,group_b=v+1,
            a0=a["first"],a1=a["last"],b0=b["first"],b1=b["last"],na=a["count"],nb=b["count"],
            signal=a.t,reverse=b.t,entry=start,exit=stop,confirmed=b.confirmed,lag=b.lag,
            first_boundary=~a.previous,entry_ok=a.valid,exit_ok=b.valid,isolated=isolated,jump=jump,ok=good,
            entry_price=a.price,exit_price=b.price,net=net,days=elapsed,stocks_known=q.stocks.metadata.to_numpy()[s]))


def aggregate(d):
    x=d[d.ok]
    if x.empty:return dict(n=0,pairs=len(d))
    win=x.net>1e-12
    return dict(n=len(x),pairs=len(d),stocks=x.s.nunique(),ret=x.net.mean(),win=win.mean(),
         median=x.net.median(),median_days=x.days.median(),days=x.days.mean(),
         max_days=x.days.max(),years_held=(x.days>250).mean(),repeat=(x.nb>1).mean(),
         loss20=(x.net<=-.2).mean(),blown=(x.net<=-1).sum(),worst=x.net.min(),best=x.net.max(),
         p05=x.net.quantile(.05),per_name=x.groupby("s").net.mean().mean(),
         per_day=x.groupby("signal").net.mean().mean(),rejected=int((~d.ok).sum()),
         provisional=int((~x.confirmed).sum()),later_lag=x.loc[x.confirmed,"lag"].median())


def main():
    q=Study();sets=load_sets(True,longer=True);flat=[];rows=[];changes=[]
    for period in PERIODS:
        for name,(buy,sell) in sets.items():
            z,d=combined(q.restrict(buy,period),q.restrict(sell,period))
            if not len(z):continue
            a=chain(q,z,d,period,"first",name)
            b=chain(q,z,d,period,"last",name)
            for side in [1,-1]:
                same=(a.side==side)&a.ok&b.ok
                for method,part in [("first",a),("last",b)]:
                    masks={"all":part.side==side,"confirmed":(part.side==side)&part.confirmed,
                        "inner":(part.side==side)&part.confirmed&~part.first_boundary,
                        "same":same,"clean":(part.side==side)&part.stocks_known&~part.jump}
                    for scope,k in masks.items():
                        if k.any():rows.append(dict(period=period,rule=name,kind=method,side=side,
                              scope=scope,**aggregate(part[k])))
                if same.any():
                    increment=b.net[same]-a.net[same]
                    changes.append(dict(period=period,rule=name,side=side,n=int(same.sum()),
                          first=a.net[same].mean(),last=b.net[same].mean(),delta=increment.mean(),
                          better=(increment>1e-10).mean(),worse=(increment< -1e-10).mean(),
                          entry_move=(a.side[same]*(b.entry_price[same]/a.entry_price[same]-1)).mean(),
                          exit_move=(a.side[same]*(b.exit_price[same]/a.exit_price[same]-1)).mean()))
            if period in ("full","old"):flat.extend([a,b])
        print(period,len(rows),flush=True)
    f=pd.DataFrame(rows)
    save(f,"pair_summary")
    save(pd.DataFrame(changes),"same_pairs")
    pd.concat(flat,ignore_index=True).to_parquet(OUT/"pairs.parquet",index=False)
    print(f.query("period=='full' and scope=='all'")[
        "rule kind side n win ret median median_days provisional".split()].round(4).to_string(index=False))


if __name__=="__main__":main()
