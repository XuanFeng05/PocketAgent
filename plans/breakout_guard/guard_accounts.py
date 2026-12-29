"""Discrete overnight accounts, paired log opportunity costs, and matched random expectations."""
from guard_ops import *


def orders(b,plan):
    d=b.tape;where=np.searchsorted(b.s,d.s.to_numpy())
    assert np.array_equal(b.s[where],d.s)
    # A cancelled sale causes no later purchase.
    sale=(plan.out<plan.back)&~d.initial.to_numpy()
    entry=(plan.out<plan.back)&(plan.back<b.hi)
    initial=np.ones(len(b.s),bool);initial[where[d.initial]]=False
    x=np.r_[np.flatnonzero(initial),where[entry]]
    t=np.r_[b.first[initial],plan.back[entry]]
    return (t,x),(plan.out[sale],where[sale],plan.at_close[sale])


def trade_arrays(t,s,hi):
    i=np.argsort(t,kind="stable")
    return np.searchsorted(t[i],np.arange(hi+1)),s[i]


def replay(m,b,plan,fee=FEE,trace=False):
    """Fully invested in this one stock or fully in cash. Index days use the exchange calendar."""
    first,s=b.first,b.s;n=len(s)
    from pair_data import STRICT_SC
    (buy_t,buy_i),(sell_t,sell_i,close)=orders(b,plan)
    assert np.all((m.flag[buy_t,s[buy_i]]&(STRICT_BUY if b.strict else BUY))>0)
    flag=np.where(close,STRICT_SC if b.strict else SELL_C,STRICT_SELL if b.strict else SELL)
    assert np.all((m.flag[sell_t,s[sell_i]]&flag)>0)
    bi,bb=trade_arrays(buy_t,buy_i,b.hi);si,ss=trade_arrays(sell_t[~close],sell_i[~close],b.hi)
    ci,cc=trade_arrays(sell_t[close],sell_i[close],b.hi)
    shares=np.zeros(n);cash=np.ones(n);inside=np.zeros(n,int);peak=np.ones(n);dd=np.zeros(n)
    record=[];prev=None
    for t in range(int(first.min()),b.hi):
        buy=bb[bi[t]:bi[t+1]];sell=ss[si[t]:si[t+1]]
        if len(buy):
            assert np.all(shares[buy]==0.)
            shares[buy]=cash[buy]/(m.o[t,s[buy]]*(1+fee));cash[buy]=0.
        if len(sell):
            assert np.all(shares[sell]>0)
            cash[sell]=shares[sell]*m.o[t,s[sell]]*(1-fee);shares[sell]=0.
        inside+=shares>0
        late=cc[ci[t]:ci[t+1]]
        if len(late):
            assert np.all(shares[late]>0.)
            cash[late]=shares[late]*m.c[t,s[late]]*(1-fee)*(1-plan.slippage)
            shares[late]=0.
        value=cash+shares*m.c[t,s]*(1-fee)
        peak=np.maximum(peak,value)
        dd=np.minimum(dd,value/peak-1)
        if trace:
            if prev is None:prev=np.ones(n)
            active=first<=t
            record.append(dict(t=t,date=m.days[t],rule=plan.name,exposure=np.mean(shares[active]>0),
                        names=active.sum(),nav=value[b.cohort].mean(),end_mean=value[active].mean(),
                        daily_log=np.mean(np.log(value[active]/prev[active]))))
            prev=value
    assert np.all(value>0)
    # Second identity: terminal wealth must be passive wealth times the product
    # of share ratios from all completed and marked cash intervals.
    passive=m.c[b.hi-1,s]/m.o[first,s]*(1-fee)/(1+fee)
    mult=np.bincount(np.searchsorted(s,b.tape.s),weights=plan.log,minlength=n)
    np.testing.assert_allclose(value,passive*np.exp(mult),atol=1.e-9,rtol=1.e-9)
    y=(np.datetime64(m.days[b.hi-1])-np.asarray(m.days[first],dtype="datetime64[D]")).astype(float)/365.2425
    d=pd.DataFrame(dict(period=b.period,rule=plan.name,s=s,first=first,cohort=b.cohort,years=y,
        ret=value-1,annual=np.where(y>=1,np.expm1(np.log(value)/np.maximum(y,1)),np.nan),
        dd=dd,invest=inside/(b.hi-first),buys=np.bincount(buy_i,minlength=n),sells=np.bincount(sell_i,minlength=n),
        held=shares>0,mark_ok=m.valid(b.hi-1,s)))
    return d,pd.DataFrame(record)


def match_original(frame):
    orig=pd.read_parquet(PRIOR/"reentry_long.parquet",filters=[("rule","=","middle")]).sort_values("s")
    for a,b in [("s","s"),("first","first"),("ret","ret"),("annual","annual"),("dd","dd"),("held","held"),
                ("invest","exposure"),("buys","buys"),("sells","sells")]:
        np.testing.assert_allclose(frame[a].to_numpy(float),orig[b].to_numpy(float),rtol=1.e-11,atol=1.e-11,equal_nan=True)


def stats(u,v,group):
    assert np.array_equal(u.s,v.s)
    diff=v.ret-u.ret;annual=v.annual-u.annual;dd=v.dd-u.dd
    scope=(abs(diff)>1.e-9)|(abs(dd)>1.e-9)
    def qcol(x):return float(x.quantile(.1)) if len(x) else np.nan
    def mean(x):return np.mean(x) if len(x) else np.nan
    metric=dict(group=group,n=len(v),base_return=u.ret.mean(),ret=v.ret.mean(),mean_edge=diff.mean(),
        median=v.ret.median(),med_edge=diff.median(),positive=(v.ret>0).mean(),
        base_ann=u.annual.median() if u.annual.notna().any() else np.nan,
        annual=v.annual.median() if v.annual.notna().any() else np.nan,
        ann_mean=v.annual.mean(),annual_gap=annual.mean(),paired=annual.median() if annual.notna().any() else np.nan,
        base_dd=u.dd.median(),dd=v.dd.median(),avg_dd=v.dd.mean(),draw_gap=dd.mean(),med_draw_gap=dd.median(),
        dd10=qcol(v.dd),base_dd10=qcol(u.dd),tail=qcol(v.ret),base_tail=qcol(u.ret),invest=v.invest.mean(),
        base_invest=u.invest.mean(),sells=v.sells.mean(),changed=int(scope.sum()),
        beat=(diff>1.e-9).mean(),lose=(diff< -1.e-9).mean(),
        help_dd=(dd>1.e-9).mean(),harm_dd=(dd< -1.e-9).mean(),
        both_better=((diff>1.e-9)&(dd>1.e-9)).mean(),both_worse=((diff< -1.e-9)&(dd< -1.e-9)).mean(),
        deepened=(dd<-.05-1.e-9).mean(),n_annual=int(annual.notna().sum()),
        lost_big=(annual.dropna()<-.05-1.e-9).mean(),
        touched_better=mean(diff[scope]>1.e-9),touched_worse=mean(diff[scope]<-1.e-9),
        joint=((v.annual>=.20)&(v.dd>=-.15)).sum() if v.annual.notna().any() else np.nan)
    return metric


def compare_accounts(u,v):
    masks={"initial":u.cohort,"later":(~u.cohort)&(u.years>=2),"multi":u.years>=2,
           "all":u.s>=0,"quoted":u.cohort&u.mark_ok}
    return [stats(u[mask],v[mask],k) for k,mask in masks.items() if mask.any()]


def inference(x,w,lag=120,boots=5000):
    # Ratio estimator for changes per selected alert, clustered on calendar dates.
    if not w.sum():return dict(effect=np.nan,n=0)
    d=x.sum()/w.sum();n=len(x);v=d+n*(x-d*w)/w.sum()
    s=hac(v,lag)
    assert abs(s["diff"]-d)<1.e-10
    r=dict(effect=d,n=int(w.sum()),n_days=int((w>0).sum()),lo=s["lo"],hi=s["hi"],p=s["p"])
    j=int(x.argmax());a=w.sum()-w[j];r["drop_best"]=(x.sum()-x[j])/a if a>0 else np.nan
    used=np.flatnonzero(w>0)
    r["blocks"]=len(np.unique(used//lag))
    r["effective_days"]=float(w.sum()**2/(w@w))
    if len(used)<2 or used[-1]-used[0]<lag or not np.isfinite(s["se"]) or s["se"]<=1.e-14:
        r.update(lo=np.nan,hi=np.nan,p=np.nan)
        return r
    if boots:
        size=min(lag,n);k=math.ceil(n/size)
        rng=np.random.default_rng(261127)
        starts=rng.integers(0,n,(boots,k));ends=starts+size;ends[:,-1]-=size*k-n
        def roll(u):
            c=np.cumsum(np.r_[0,u,u])
            return (c[ends]-c[starts]).sum(1)
        weight=roll(w);value=roll(x);valid=weight>1.e-10
        if valid.any():r["boot_lo"],r["boot_hi"]=np.quantile(value[valid]/weight[valid],[.025,.975])
    return r


def gain_test(m,b,plan,f,mask=None,boots=5000):
    d=b.tape
    use=~d.initial.to_numpy()
    if mask is not None:use&=np.asarray(mask)
    decision=np.where(plan.back<d.back.to_numpy(),plan.back-1-b.delay,d.signal.to_numpy())
    t=decision[use]-b.lo;s=d.s.to_numpy()[use]
    selected=plan.chosen[use];v=plan.delta[use];potential=plan.all_delta[use]
    n=b.hi-b.lo
    def sumday(x):return np.bincount(t,weights=x,minlength=n)
    weight=sumday(selected.astype(float))
    result={"trade":inference(sumday(v),weight,boots=boots)}
    if plan.action not in ("restore","mixed"):
        board=m.board[s]
        a=f.r5.to_numpy()[use]
        atr=f.atrp.to_numpy()[use]
        groups={"day":t,"board":t*3+board,
                "style":((t*3+board)*3+np.searchsorted([0.,.1],a))*2+(atr>.045)}
        for key,index in groups.items():
            count=np.bincount(index)
            totals=np.bincount(index,weights=potential)
            reference=totals[index]/count[index]
            z=inference(sumday(v-selected*reference),weight,boots=boots)
            z["expected"]=float(np.sum(selected*reference)/max(selected.sum(),1))
            z["varied"]=int(((np.bincount(index,weights=selected)>0)&
                           (np.bincount(index,weights=selected)<count)).sum())
            result[key]=z
    return result


def validate_anchor():
    m=Market();b=reference(m,"full")
    v=make(m,b,"base")
    df,_=replay(m,b,v)
    match_original(df)
    print("reconciled",len(df),int(b.cohort.sum()),len(b.tape))
    print(df.loc[df.cohort,["annual","dd"]].median())


if __name__=="__main__":validate_anchor()
