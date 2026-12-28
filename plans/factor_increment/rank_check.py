"""Within-day ordering on frozen baseline attempts, with equal expected slot counts."""
from factor_replay import *
from efi_stats import holm


def pool(q,x,period,side):
    offers=load_legs(period)
    base=offers[unfiltered(offers,q)].copy()
    fail=pd.read_parquet(OUT/("fail_"+period+".parquet"))
    i=np.searchsorted(base.id,fail.id)
    prior=base.iloc[np.maximum(i-1,0)].reset_index(drop=True)
    free=(i==0)|(prior.s!=fail.s)|(prior.next_t<=fail.signal)
    miss=fail[free].copy()
    if period in ("test","full"):
        old=pd.read_parquet(TURNS/("miss_"+period+"_balanced_limits.parquet"))
        np.testing.assert_array_equal(x.z[miss.id],q.ids(old.s,old.signal))
    part=base[base.side==side].copy()
    lost=part.signal[part.net.isna()].unique()
    bad=miss[(miss.side==side)&(miss.reason!="pending")].copy()
    columns=["id","s","signal","net"]
    a=pd.concat([part[columns].assign(fill=True),bad.assign(net=0.,fill=False)[columns+["fill"]]],ignore_index=True)
    return a[~a.signal.isin(lost)].copy(),len(lost)


def budgets(n0,n1,k):
    seats=np.minimum(n0+n1,k)
    p1=np.minimum(seats,n1)
    p0=seats-p1
    return seats,np.nan_to_num(safe(p0,n0)),np.nan_to_num(safe(p1,n1))


def rank(t,pnl,fill,preferred,k,n,h):
    count=np.bincount(t,minlength=n)
    yes=np.bincount(t[preferred],minlength=n)
    no=count-yes
    seats,p0,p1=budgets(no,yes,k)
    basic=np.nan_to_num(safe(seats,count))[t]
    chosen=np.where(preferred,p1[t],p0[t])
    weights=chosen-basic
    total=seats.sum()
    assert np.allclose(np.bincount(t,weights=chosen,minlength=n),seats)
    daily=np.bincount(t,weights=weights*pnl,minlength=n)
    alpha=daily.sum()/total
    chance=(count>k)&(yes>0)&(no>0)
    estimator=alpha+n*(daily-seats*alpha)/total
    e=hac(estimator,2*h)
    mean=safe(daily,seats)
    result=dict(pool=len(t),seats=total,dates=int((count>0).sum()),crowded=int((count>k).sum()),
          split=int(chance.sum()),base=(basic*pnl).sum()/total,net=(chosen*pnl).sum()/total,
          diff=alpha,lo=e["lo"],hi=e["hi"],p=e["p"] if chance.sum()>=2 and e["se"]>0 else 1.,
          win=(chosen*(pnl>1.e-12)).sum()/total,ref_win=(basic*(pnl>1.e-12)).sum()/total,
          loss10=(chosen*(pnl<=-.10)).sum()/total,base_loss10=(basic*(pnl<=-.10)).sum()/total,
          fill=(chosen*fill).sum()/total,base_fill=(basic*fill).sum()/total,
          dates_delta=np.nanmean(mean),different_dates=mean[chance].mean() if chance.any() else np.nan)
    return result


def main():
    q,x=inputs();rules=lock();labels,v=features();rows=[]
    for period in ["test","early","late","middle","old","full"]:
        lo,hi=q.span(period)
        for side in SIDES:
            d,missing=pool(q,x,period,side)
            t=d.signal.to_numpy()-lo;returns=d.net.to_numpy();fill=d["fill"].to_numpy()
            for a in rules:
                if a.side!=side or a.keep<0:continue
                flags=v[a.id,d.id.to_numpy()]
                preferred=(flags==a.keep)|(flags<0)
                for k in (1,5,10):
                    res=rank(t,returns,fill,preferred,k,hi-lo,20 if side==1 else 60)
                    rows.append(dict(period=period,key=a.key,id=a.id,keep=a.keep,side=side,k=k,
                                lost_dates=missing,**res))
        print(period,len(rows),flush=True)
    result=pd.DataFrame(rows)
    test=(result.period=="test")&(result.k==5)
    result.loc[test,"holm"]=holm(result.loc[test,"p"])
    save(result,"ranks_by_day")
    r=result[test].merge(labels[["key","label"]],on="key")
    print(r.query("holm<.05 and diff>0").nlargest(8,"diff")[
           "side key label split crowded base net diff lo hi holm".split()].round(5).to_string(index=False))
    print(r.query("key in ['jump1','menu_buy_broad','prior_093','pulse_fast','menu_sell_v_rsi']")[
           "side key split crowded base net diff lo hi holm".split()].round(5).to_string(index=False))


if __name__=="__main__":main()
