"""Capacity sensitivity: fixed-duration, fixed-calendar baskets, no substitution at opening."""
from cash_clock import *
from capital_split import scaled

SEED=20261228
REPS=2000


def lottery(n,num,k,t,salt):
    rng=np.random.default_rng([SEED,t,salt])
    if n<=k:return np.broadcast_to(np.arange(n),(num,n))
    # Partial Fisher-Yates in rank space. Each ordered subset has probability 1/(n)_k.
    choice=np.empty((num,k),int)
    for j in range(k):
        a=rng.integers(0,n-j,size=num)
        if j:
            for v in np.sort(choice[:,:j],axis=1).T:a+=(a>=v)
        choice[:,j]=a
    return choice


def equity(P,s,t,h=20):
    # After the nominated close use only its prices. A failed entry contributes zero cash return.
    bought=(P["flag"][t+1,s]&BUY)>0
    result=np.zeros((len(s),h),float)
    v=s[bought];ix=np.arange(t+1,t+1+h)
    if len(v):
        prices=P["close"][ix[:,None],v].T
        valid=P["barrier"][ix[:,None],v].T==P["barrier"][t+1,v,None]
        if not valid.all():
            price_at=np.maximum.accumulate(np.where(valid,np.arange(h),0),axis=1)
            prices=prices[np.arange(len(v))[:,None],price_at]
        result[bought]=profit(1,prices/P["open"][t+1,v,None])
    restricted=int(((P["flag"][t+h,v]&SELL_C)==0).sum())
    return result,int(bought.sum()),restricted


def schedule(q,x,p,gate,k=5,h=20,gap=1):
    """Every trial shares the same dates. Names offered in an active batch cannot be offered twice."""
    lo,hi=q.span(p);ticks=x.t
    release=np.full(k,lo-1);held=np.zeros(q.S,int)
    ids=np.flatnonzero((ticks>=lo)&(ticks+h<hi)&(x.d==1))
    out=[]
    for t in np.unique(ticks[ids]):
        if not gate[t]:continue
        if out and t-out[-1][0]<gap:continue
        slot=int(np.argmin(release))
        if release[slot]>t:continue
        names=x.s[ids[ticks[ids]==t]]
        available=names[held[names]<=t]
        if not len(available):continue
        held[available]=t+h
        release[slot]=t+h
        out.append((t,slot,available))
    return out


def simulate(q,P,x,p,gate,mkt=False,reps=REPS,k=5,h=20,gap=1):
    lo,hi=q.span(p);days=schedule(q,x,p,gate,k,h,gap)
    equity_by_lane=np.full((reps+1,k),1./k)
    move=np.zeros((reps+1,hi-lo))
    names=filled=limited=0
    for t,lane,s in days:
        candidates_=np.flatnonzero(P["valid"][t]) if mkt else s
        if not len(candidates_):continue
        prices,fills,bad=equity(P,candidates_,t,h)
        names+=len(candidates_);filled+=fills;limited+=bad
        choice=lottery(len(candidates_),reps,5,t,int(mkt))
        sampled=prices[choice].sum(axis=1)/5
        # Last path is the deterministic full peer expectation, with the same cash rule for small pools.
        batch=np.vstack([sampled,prices.sum(0)/max(5,len(candidates_))])
        pnl=batch*equity_by_lane[:,lane,None]
        move[:,t+1-lo:t+1-lo+h]+=np.diff(pnl,axis=1,prepend=0.)
        equity_by_lane[:,lane]+=pnl[:,-1]
    nav=1.+np.cumsum(move,axis=1)
    np.testing.assert_allclose(nav[:,-1],equity_by_lane.sum(1),atol=1.e-11)
    dd=1-np.min(nav/np.maximum.accumulate(nav,axis=1),axis=1)
    length=(pd.Timestamp(str(q.days[hi-1]))-pd.Timestamp(str(q.days[lo]))).days/365.2425
    annual=nav[:,-1]**(1./length)-1
    row=dict(batches=len(days),opportunities=names,entries=filled,end_limited=limited,
            trials=reps,all_annual=annual[-1],all_dd=dd[-1],loss=(annual[:-1]<0).mean(),
            over15=(dd[:-1]>.15).mean())
    for label,a in [("annual",annual),("dd",dd)]:
        for stat,y in zip(["p05","p25","p50","p75","p95"],np.quantile(a[:-1],[.05,.25,.5,.75,.95])):
            row[label+"_"+stat]=y
    return row,annual[:-1],dd[:-1]


def main():
    q,x=inputs();P=panel();gates=definitions(read("market_daily"))
    result=[];comparison=[]
    for p in ["test","early","late","full","middle","old"]:
        for key in ["always","weak80","dual_up","streak"]:
            for mkt in (False,True):
                row,y,r=simulate(q,P,x,p,gates[key],mkt=mkt)
                result.append(dict(period=p,policy=key,universe="market" if mkt else "selected",**row))
                if not mkt:stocks=(y,r)
                else:
                    comparison.append(dict(period=p,policy=key,positive=(stocks[0]>y).mean(),
                        med_diff=np.median(stocks[0]-y),risk_diff=np.median(stocks[1]-r)))
                if key=="always" and not mkt:reference=(y,r)
                if key=="weak80" and not mkt:
                    comparison.append(dict(period=p,policy="weak80_vs_always",positive=(y>reference[0]).mean(),
                            med_diff=np.median(y-reference[0]),risk_diff=np.median(r-reference[1])))
        print(p,len(result),flush=True)
        save(pd.DataFrame(result),"sample5");save(pd.DataFrame(comparison),"sample5_pairs")
    print(pd.DataFrame(result).query("period=='test'")[[
       "policy","universe","batches","annual_p05","annual_p50","annual_p95","dd_p50","over15"]].round(4).to_string(index=False))


if __name__=="__main__":main()
