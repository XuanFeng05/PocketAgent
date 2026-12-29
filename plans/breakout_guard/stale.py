"""Revisit risk after its training horizon. New triggers use only the observations to date."""
from guard_accounts import *


def checkpoints(m,b):
    d=b.tape
    s=d.s.to_numpy();sale=d.sold.to_numpy();ends=d.back.to_numpy()
    starts=d.exit_price.to_numpy()
    masks={};taken={};detail=[]
    for h in [20,40,60]:
        t=sale+h-1
        at=np.flatnonzero((t+1<ends)&~d.initial.to_numpy())
        sec=s[at];u=t[at]
        span=u[:,None]-np.arange(h)
        quote=m.valid(span,sec[:,None])
        prices=m.c[span,sec[:,None]]
        present=prices[:,0]
        ret=present/starts[at]-1
        low=prices.min(1)/starts[at]-1
        high=prices.max(1)/starts[at]-1
        score=m.rank(u,sec)
        ready=quote.all(1)&(score>FLOOR)&(score<=RESET)
        available=(m.flag[u+1,sec]&BUY)>0
        next_px=m.o[u+1,sec]
        volatility=m.atr(d.signal.to_numpy()[at],sec)/starts[at]
        categories=dict(all=ready,steady=(low>=-.05-1.e-10)&(ret>=-1.e-10)&(ret<=.10+1.e-10),
           soft=low>=-.05-1.e-10,extended=ret>.10+1.e-10,lower=ret<-.1-1.e-10,green=ret>=-1.e-10,
           atr=(low>=-volatility)&(ret>=-1.e-10)&(ret<=2*volatility))
        detail.append(pd.DataFrame(dict(i=at,h=h,s=sec,day=u,now=ret,low=low,high=high,rank=score,ok=ready,free=available,
                   early_px=next_px,steady=categories["steady"],filter=ready&available&categories["steady"])))
        for k,gate in categories.items():
            idx=at[ready&available&gate]
            out=ends.copy();out[idx]=t[idx]+1
            taken[(k,h)]=out
    for k in categories:
        for age in [20,40,60]:
            masks[k+str(age)]=taken[k,age]
        masks[k+"_repeat"]=np.minimum.reduce([taken[k,h] for h in (20,40,60)])
    return masks,pd.concat(detail,ignore_index=True)


def restore_live(m,b,repeated):
    """Allow a genuine new sell signal after an early purchase; no reference back dates."""
    s=b.s;n=len(s)
    units=np.zeros(n);cash=np.ones(n);peak=cash.copy();dd=units.copy()
    next_ok=np.zeros(n,int);last=np.full(n,-99999,int)
    since=last.copy();prior=np.ones(n);valid=np.zeros(n,bool);trough=np.ones(n)
    sell_count=np.zeros(n,int);returns=sell_count.copy();inside=sell_count.copy()
    extras=[]
    for t in range(b.lo+1,b.hi):
        rank=m.rank(t-1,s);init=b.first==t;held=units>0
        alarm=(rank<=FLOOR)&(t>=next_ok)&(t>=b.first)
        next_ok[alarm]=t+20
        last[alarm&held]=t
        active=~held&(t>b.first)
        ref=m.c[t-1,s]
        valid&=m.valid(t-1,s)
        trough=np.minimum(trough,ref)
        horizon=t-since
        day=(horizon==20)|((horizon==40)&repeated)|((horizon==60)&repeated)
        again=active&day&valid&(rank>FLOOR)&(rank<=RESET)&(trough>=prior*(.95-1.e-10))&(
              ref>=prior*(1.-1.e-10))&(ref<=prior*(1.10+1.e-10))
        flags=m.flag[t,s];op=m.o[t,s]
        exit_now=held&(t-last<19)&((flags&SELL)>0)
        buy=~held&((init&~alarm)|(active&((rank>RESET)|again)&((flags&BUY)>0)))
        if (again&buy).any():extras.extend(zip(s[again&buy].tolist(),[t]*np.sum(again&buy)))
        prior[exit_now]=op[exit_now];trough[exit_now]=np.inf;valid[exit_now]=True
        since[exit_now]=t
        cash[exit_now]=units[exit_now]*op[exit_now]*(1-FEE);units[exit_now]=0.
        units[buy]=cash[buy]/(op[buy]*(1+FEE));cash[buy]=0.
        last[buy]=-99999
        sell_count+=exit_now;returns+=again&buy
        value=cash+units*m.c[t,s]*(1-FEE);inside+=units>0
        peak=np.maximum(peak,value);dd=np.minimum(dd,value/peak-1.)
    years=(np.datetime64(m.days[b.hi-1])-np.asarray(m.days[b.first],dtype="datetime64[D]")).astype(float)/365.2425
    paths=pd.DataFrame(dict(s=s,years=years,first=b.first,annual=np.where(years>=1,
        np.expm1(np.log(value)/np.maximum(years,1.)),np.nan),ret=value-1,dd=dd,invest=inside/(b.hi-b.first),
        early=returns,sells=sell_count,cohort=b.cohort))
    return paths,extras


def study(m,b):
    p0=make(m,b,"base");d0,_=replay(m,b,p0)
    rules,t=checkpoints(m,b)
    rows=[];accounts=[];series=[]
    for key,day in rules.items():
        act=day<b.tape.back.to_numpy();primary=key in ("steady20","steady_repeat")
        q=make(m,b,key,back=day,mask=act,action="restore")
        stat=paired_stats(b.tape,p0,q);sub=paired_stats(b.tape,p0,q,mask=act)
        rows.append(dict(period=b.period,rule=key,all_count=act.sum(),gain=q.delta.sum(),sub_protect=sub['protection'],
                  sub_keep=sub['keep10'],beat=(q.delta[act]>0).mean(),**stat))
        if primary or key=="all20":
            new,_=replay(m,b,q)
            for v in compare_accounts(d0,new):accounts.append(dict(period=b.period,rule=key,**v))
            if primary:
                live,extra=restore_live(m,b,key=="steady_repeat")
                assert live.early.sum()==len(extra)
                for v in compare_accounts(d0,live):accounts.append(dict(period=b.period,rule=key+"_new_alarms",**v))
            if b.period=="full" and primary:
                series.append(new.assign(test=key));series.append(live.assign(test=key+"_new_alarms"))
    if b.period=="full":
        t.to_parquet(OUT/"stale/checks.parquet",index=False)
        pd.concat(series,ignore_index=True).to_parquet(OUT/"stale/trades.parquet",index=False)
        cases=t[t.s.isin([856,915])].copy()
        cases["date"]=m.days[cases.day];save(cases,"stale/focus")
    print(b.period,len(b.tape),flush=True)
    return pd.DataFrame(rows),pd.DataFrame(accounts)


if __name__=="__main__":
    with study_command(OUT/"stale"):
        m=Market();(OUT/"stale").mkdir(parents=True,exist_ok=True)
        items=[study(m,reference(m,k)) for k in ["dev","late","early","full"]]
        y,u=(pd.concat(v,ignore_index=True) for v in zip(*items))
        save(y,"stale/events");save(u,"stale/accounts")
        print(y[y.rule.isin(["steady20","steady_repeat","all20"])][
             ["period","rule","all_count","chosen_log","pain_reduction","protection","keep10","up20","up50"]].round(4).to_string(index=False))
