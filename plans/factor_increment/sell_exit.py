"""Same original sell prompts; compare selling now with a delayed sale upon passing one filter."""
from trade_clock import *
from event_study import lock
from pair_data import STRICT_SELL


def next_open(q):
    index=np.full(q.bars.shape,q.T,dtype="<i2")
    t=np.arange(q.T)
    for start in range(0,q.S,128):
        sl=slice(start,start+128)
        free=np.where((q.bars["flag"][sl]&SELL)>0,t,q.T)
        index[sl]=np.minimum.accumulate(free[:,::-1],axis=1)[:,::-1]
    return index


def waiting_cohort(q,x,period,h):
    lo,hi=q.span(period)
    sell=x.z[(x.d<0)&era(x,q,period,h+1)]
    anchors=throttle(sell,q.T,h+1,maximum=0,window=h+1)
    z=anchors[q.traded(anchors,-1)]
    return z,np.searchsorted(x.z,z),len(anchors)-len(z)


def delay(q,x,raw,admission,anchors,hi,h,nxt,barrier):
    """All known sell conditions are frozen through their respective signal closes."""
    pool=raw[admission]
    start=anchors+1
    sid=start//q.T
    hard=anchors+h
    cond=np.searchsorted(pool,anchors,side="right")
    when=pool[np.minimum(cond,len(pool)-1)]
    take=(cond<len(pool))&(when<=hard)
    due=np.where(take,when,hard)+1
    why=np.where(take,np.where(x.d[np.searchsorted(x.z,when)]>0,2,1),0)
    exit_day=nxt[sid,due%q.T]
    exit_=sid*q.T+np.minimum(hi-1,exit_day)
    clear=barrier[exit_]==barrier[start]
    good=(exit_day<hi)&clear
    gains=q.flat["op"][exit_[good]]/q.flat["op"][start[good]]-1.
    return good,gains,exit_day[good]-start[good]%q.T,why[good],exit_day[good]>due[good]%q.T


def exposure(q,x,period,v,rule,baseline):
    # A bound on the number of long positions a stricter sell condition could have changed directly.
    raw=baseline[(baseline.side==1)&baseline.net.notna()]
    early=raw[raw.reason=="opposite"]
    mark=q.ids(early.s,early.opposite)
    at=np.searchsorted(x.z,mark)
    assert np.array_equal(x.z[at],mark) and (x.d[at]<0).all()
    blocked=v[rule.id,at]==1-rule.keep
    return len(raw),len(early),int(blocked.sum())


def run():
    q,x=inputs();labels,v=features()
    rules=[r for r in lock() if r.side==-1 and r.keep>=0]
    nxt=next_open(q);barrier=isolated(q)
    rows=[];held=[]
    for period in ["test","early","middle","late","full","old"]:
        lo,hi=q.span(period)
        legs=load_legs(period)
        base=legs[unfiltered(legs,q)]
        for h in (5,20):
            start,loc,missed=waiting_cohort(q,x,period,h)
            for a in rules:
                if h==20:
                    total,early,changed=exposure(q,x,period,v,a,base)
                    held.append(dict(period=period,key=a.key,held=total,by_signal=early,exit_rejected=changed))
                pass_through=(x.d==1)|(v[a.id]!=1-a.keep)
                flagged=~pass_through[loc]
                z=start[flagged]
                if not len(z):continue
                ok,pnl,elapsed,reason,locked=delay(q,x,x.z,pass_through,z,hi,h,nxt,barrier)
                if not ok.any():continue
                t=z[ok]%q.T-lo
                mean=safe(np.bincount(t,weights=pnl,minlength=hi-lo-h-1),np.bincount(t,minlength=hi-lo-h-1))
                e=hac(mean,max(20,2*h))
                rows.append(dict(period=period,horizon=h,key=a.key,keep=a.keep,base=len(start),miss_base=missed,
                       delayed=len(z),n=len(pnl),invalid=int((~ok).sum()),net=pnl.mean(),median=np.median(pnl),
                       p05=np.quantile(pnl,.05),better=(pnl>1.e-12).mean(),worse=(pnl< -1.e-12).mean(),
                       worse10=(pnl<=-.1).mean(),better10=(pnl>=.1).mean(),elapsed=elapsed.mean(),
                       sold_next=(reason==1).mean(),opposite=(reason==2).mean(),expired=(reason==0).mean(),
                       slipped=locked.sum(),whole_delta=pnl.sum()/(len(start)-int((~ok).sum())),**e))
        print(period,len(rows),flush=True)
    r=pd.DataFrame(rows);save(r,"waiting")
    save(pd.DataFrame(held),"exit_opportunities")
    print(r.query("period=='test' and horizon==20 and key in ['jump1','prior_093','pulse_fast','menu_sell_latest_sideline']")[
        "key base n net median better diff lo hi sold_next".split()].round(4).to_string(index=False))


if __name__=="__main__":run()
