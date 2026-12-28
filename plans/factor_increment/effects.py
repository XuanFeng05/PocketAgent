"""A single new condition on the frozen alert tape. Positive and negative partitions never overlap."""
from increment_data import *

KEYS=["count","net","win","natural","loss10","gain10"]


def bh(p):
    p=np.asarray(p,float);n=len(p)
    order=np.argsort(p,kind="stable");q=np.empty(n)
    q[order]=np.minimum.accumulate((p[order]*n/np.arange(1,n+1))[::-1])[::-1].clip(0,1)
    return q


def totals(t,net,raw,n):
    m=np.stack([np.bincount(t,weights=k,minlength=n) for k in
          (None,net,net>1.e-12,raw,net<=-.1+1e-12,net>=.1-1.e-12)],axis=1)
    return m


def market_effect(y,z,h):
    """Daily mean difference influence on the full calendar; no simultaneous arm required."""
    a=np.isfinite(y);b=np.isfinite(z)
    if min(a.sum(),b.sum())<2:return None
    assert not np.any(a&b)
    u=y[a].mean();v=z[b].mean();n=len(y)
    residual=np.zeros(n)
    residual[a]=n*(y[a]-u)/a.sum()
    residual[b]=-n*(z[b]-v)/b.sum()
    effect=hac(residual+(u-v),max(20,2*h))
    effect["days"]=int(a.sum()+b.sum())
    return effect


def effect(y,z,h,market=False):
    if market:
        out=market_effect(y,z,h)
        if out is None:return dict(days=int(np.isfinite(y).sum()+np.isfinite(z).sum()),
              se=np.nan,diff=np.nan,lo=np.nan,hi=np.nan,p=np.nan)
        return out
    return hac(y-z,max(20,2*h))


def tier_spread(t,yes,no,tier,net,n):
    idx=t*3+tier
    a=np.bincount(idx[yes],minlength=n*3)
    b=np.bincount(idx[no],minlength=n*3)
    an=np.bincount(idx[yes],weights=net[yes],minlength=n*3)
    bn=np.bincount(idx[no],weights=net[no],minlength=n*3)
    w=np.minimum(a,b)
    value=np.nan_to_num(safe(an,a)-safe(bn,b))*w
    return safe(value.reshape(n,3).sum(1),w.reshape(n,3).sum(1)),int(w.sum())


def measure(t,net,raw,mask,tier,n,h,market=False,detail=False):
    yes=mask==1;no=mask==0
    counts=dict(n=len(mask),yes=int(yes.sum()),no=int(no.sum()),unknown=int((mask<0).sum()))
    left=totals(t[yes],net[yes],raw[yes],n)
    right=totals(t[no],net[no],raw[no],n)
    if min(counts["yes"],counts["no"])==0:
        return dict(**counts,days=0,enough=False,p=np.nan,diff=np.nan,paired_left=0,paired_right=0)
    lm=left[:,0]>0;rm=right[:,0]>0
    compared_l=lm if market else lm&rm;compared_r=rm if market else lm&rm
    lp=int(left[compared_l,0].sum());rp=int(right[compared_r,0].sum())
    # Market timing has one observation per date. The stock-share minimum is for stock tests only.
    if market:ok=bool(min(lm.sum(),rm.sum())>=30)
    else:
        ok=bool(compared_l.sum()>=40 and min(lp,rp)>=200 and
            min(counts["yes"],counts["no"])>=.05*(counts["yes"]+counts["no"]))
    l=safe(left[:,1:],left[:,0,None]);r=safe(right[:,1:],right[:,0,None])
    est=effect(l[:,0],r[:,0],h,market)
    res=dict(**counts,**est,enough=ok,paired_left=lp,paired_right=rp,days_left=int(lm.sum()),days_right=int(rm.sum()))
    if lp==0 or rp==0:return res
    for i,k in enumerate(KEYS[1:]):
        res["yes_"+k]=l[compared_l,i].mean();res["no_"+k]=r[compared_r,i].mean()
    res["event_yes"]=net[yes].mean();res["event_no"]=net[no].mean()
    if detail:
        w=effect(l[:,1],r[:,1],h,market)
        res.update(win_diff=w["diff"],win_lo=w["lo"],win_hi=w["hi"],win_p=w["p"])
        if not market:
            adjusted,count=tier_spread(t,yes,no,tier,net,n)
            e=hac(adjusted,max(20,2*h))
            res.update(tier_n=count,tier_diff=e["diff"],tier_days=e["days"],tier_lo=e["lo"],tier_hi=e["hi"])
    return res


def subset(x,book,side,period,h):
    lo,hi=x.q.span(period)
    net=book["net"+str(h)].to_numpy()
    raw=book["move"+str(h)].to_numpy()
    valid=era(x,x.q,period,h)&(x.d==side)&np.isfinite(net)
    ids=np.flatnonzero(valid)
    return ids,x.t[ids]-lo,net[ids],raw[ids],x.tier[ids],hi-lo-h


def train(q,x,book,labels,v):
    result=[]
    for side in SIDES:
        ids,t,net,raw,tier,n=subset(x,book,side,"early",20)
        for j,r in enumerate(labels.itertuples()):
            if r.key.startswith(("menu_","priority_")) and ("buy_" if side==1 else "sell_") not in r.key:continue
            m=measure(t,net,raw,v[j,ids],tier,n,20,r.market)
            if not np.isfinite(m["diff"]):take=-1
            else:take=int(m["diff"]>0)
            result.append(dict(side=side,key=r.key,id=j,keep=take,market=r.market,**m))
    df=pd.DataFrame(result)
    save(df,"early_lock")
    plan=[dict(side=int(a.side),key=a.key,id=int(a.id),market=bool(a.market),
               keep=int(a.keep),enough=bool(a.enough)) for a in df.itertuples()]
    doc("lock",dict(hashes=obj("input_hashes"),choices=plan))
    print(df.groupby(["side","market"]).agg(rules=("key","size"),support=("enough","sum"),
        direction_set=("keep",lambda s:(s>=0).sum())),flush=True)
    print(hashlib.sha256((OUT/"lock.json").read_bytes()).hexdigest(),flush=True)


if __name__=="__main__":
    q,x=inputs();book=pd.read_parquet(OUT/"alerts.parquet")
    train(q,x,book,*features())
