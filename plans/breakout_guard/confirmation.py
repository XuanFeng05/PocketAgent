"""After a breakout, distinguish gains already printed from the next tradable return."""
from guard_accounts import *
from guard_features import *


def subset(b,index):
    return Book(b.period,b.lo,b.hi,b.s,b.first,b.tape.iloc[np.flatnonzero(index)].reset_index(drop=True),b.excluded,b.delay,b.strict)


def classification(m,b,f,k):
    d=b.tape;s=d.s.to_numpy()
    t=d.signal.to_numpy();u=t+k
    trade=u+1
    eligible=(trade<b.hi)&~d.initial.to_numpy()&(d.sold.to_numpy()==t+1)
    idx=np.minimum(u,b.hi-1)
    near=np.minimum(trade,b.hi-1)
    valid=eligible&m.valid(idx,s)&((m.flag[near,s]&BUY)>0)
    c=m.c[idx,s];h=f.high.to_numpy()
    gain=c/f.close.to_numpy()-1
    alpha=(1+gain)*m.index[t]/m.index[idx]-1
    broken=f.new60.to_numpy()
    old=f.top60.to_numpy()
    daily=t[:,None]+np.arange(1,k+1)
    daily=np.minimum(daily,b.hi-1)
    complete=m.valid(daily,s[:,None]).all(1)
    supported=(np.min(m.c[daily,s[:,None]],axis=1)>=old-.5*f.atr.to_numpy())
    retest=(np.min(m.low(daily,s[:,None]),axis=1)<=old+.25*f.atr.to_numpy())&supported
    vol=m.q.f["vol"][s,idx]
    rank=m.rank(idx,s)
    sample=valid&broken&complete
    cash=d.back.to_numpy()>trade
    still=(c>old)&supported
    fast=(c>h)&(alpha>0)
    return trade, sample, {
        "all_breaks":sample, "lost":sample&(c<=old),
        "stands":sample&still, "strong":sample&still&fast,
        "retest":sample&retest&fast, "cooled":sample&still&(vol<1)&(rank>FLOOR),
        "still_hot":sample&still&(rank<=FLOOR),
        "rel_up":sample&(alpha>0),"rel_down":sample&(alpha<0),
        "held_but_not_higher":sample&still&~fast,
    },cash


def evaluate(m,b,f):
    result=[];d=b.tape
    for k in (2,5,10):
        t,active,groups,waiting=classification(m,b,f,k)
        if not active.any():continue
        sub=subset(b,active);sub.tape["sold"]=t[active]
        yp=outcomes(m,sub)
        past=sub.tape
        price=m.o[past.sold,past.s]
        gain=price/past.exit_price.to_numpy()-1
        extra=past.in_price.to_numpy()/price-1
        for name,flag in groups.items():
            mask=flag[active]
            for key,eligible in [("all",mask),("cash",mask&waiting[active])]:
                y=yp[eligible];keep=eligible&past.closed.to_numpy()&waiting[active]
                if not len(y):continue
                result.append(dict(period=b.period,wait=k,group=name,sample=key,n=len(y),
                    days=past.signal[eligible].nunique(),prior=gain[eligible].mean(),n60=y.run60.notna().sum(),
                    run60=y.run60.mean(),fall60=y.fail60.mean(),f5=y.f5.mean(),f20=y.f20.mean(),f60=y.f60.mean(),
                    end20=(y.f20.dropna()>0).mean(),n_early=keep.sum(),advantage=np.mean(extra[keep]) if keep.any() else np.nan,
                    log=np.mean(np.log1p(extra[keep])) if keep.any() else np.nan))
    return pd.DataFrame(result)


def confirmations(m,b):
    """Index all closes of normal cash intervals. Use nothing after the candidate confirmation close."""
    d=b.tape;cash=~d.initial.to_numpy();L=np.where(cash,np.maximum(d.back-d.sold-b.delay-1,0),0)
    ids=np.repeat(np.arange(len(L)),L)
    age=np.arange(len(ids))-np.repeat(np.cumsum(L)-L,L)
    today=d.sold.to_numpy()[ids]+age;entry=today+1+b.delay
    names=d.s.to_numpy()[ids]
    ok=m.valid(today,names)&((m.flag[entry,names]&(STRICT_BUY if b.strict else BUY))>0)
    t=today[ok];s=names[ok];event=ids[ok];nextday=entry[ok]
    return t,s,event,nextday


def broad_orders(m,b):
    t,s,ix,nxt=confirmations(m,b)
    d=b.tape
    p=m.c[t,s];open_price=d.exit_price.to_numpy()[ix]
    r=m.rank(t,s);k=t-d.sold.to_numpy()[ix]
    vol=m.q.f["vol"][s,t]
    price0=m.c[t-1,s]
    change=p/price0-1
    x5=p/m.c[t-5,s]*m.index[t-5]/m.index[t]-1
    weak=m.p["bias"][t,s]<0
    self_new=p>open_price
    deep=p<.9*open_price
    below=m.cal.below.to_numpy();inc=m.cal.inc.to_numpy()
    stress=below[t]>=.80
    rebound=(pd.Series(below).shift(1).rolling(5).max().to_numpy()[t]>=.80)&(inc[t]>=.80)
    gate=m.cal.gate.to_numpy()[t].astype(bool)
    ready=r>FLOOR
    quiet=(vol<1)&(change>0)
    warm=(change>0)&(x5>0)&m.valid(t-1,s)&m.valid(t-5,s)
    filters={
      "thaw":ready&rebound&warm,
      "thaw_soft":ready&rebound&warm&weak,
      "thaw_profit":ready&rebound&warm&~self_new,
      "thaw_all":ready&rebound,
      "market":ready&stress,
      "cheap":ready&stress&weak,
      "profit":ready&stress&weak&deep,
      "mild":(r>.3)&stress&weak,
      "panic":ready&gate,
      "panic_weak":ready&gate&weak,
      "panic_mild":(r>.3)&gate&weak,
      "severe":ready&(below[t]>=.90)&weak,
      "panic_rally":ready&gate&warm,
      "quiet":(r>.3)&quiet&(x5>0)&(k>=5),
      "quiet_gain":(r>.30)&quiet&(x5>0)&(k>=5)&self_new,
      "rally":ready&(inc[t]>=.8)&warm,
      "age20":(r>.40)&(k>=20),"reclaim":(r>.4)&(k>=5)&quiet&self_new,
      "thin":(r>.4)&(vol<1)&(k>=5)&(p>=.95*open_price),
      "rebuy40":r>.4,
    }
    orders={}
    for name,when in filters.items():
        day=d.back.to_numpy().copy()
        np.minimum.at(day,ix[when],nxt[when]);orders[name]=day
    return orders


def explore():
    m=Market();b=reference(m);f=get_features(b)
    q=evaluate(m,b,f);save(q,"development/confirmation")
    base=make(m,b,"base")
    out=[]
    for key,day in broad_orders(m,b).items():
        opt=make(m,b,key,back=day,mask=day<b.tape.back,action="restore")
        z=paired_stats(b.tape,base,opt)
        altered=opt.chosen
        annual=pd.Series(opt.delta).groupby(b.tape.year).sum()
        daily=pd.Series(opt.delta[altered]).groupby(day[altered]).sum()
        out.append(dict(rule=key,changed_days=len(daily),up_years=(annual>0).sum(),drop_day=daily.sum()-daily.max(),
                    drop_year=annual.sum()-annual.max(),log_all=daily.sum(),**z))
    a=pd.DataFrame(out)
    save(a,"development/rebuy")
    print(a[["rule","changed_days","up_years","drop_day","drop_year","log_all","chosen","pain_reduction",
             "protection","keep10"]].sort_values("log_all",ascending=False).round(4).to_string(index=False))


if __name__=="__main__":
    with study_command(OUT):explore()
