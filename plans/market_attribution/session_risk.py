"""Lower and stress drawdown limits with observed opens and conservative non-synchronous extremes."""
from cash_clock import *
from pacing import acceptable


def interval(q,P,book,cases,nav,limit,price_ranges):
    lo,hi=book.lo,book.hi
    gaps=np.zeros((hi-lo,3))
    for row in cases.itertuples():
        value=row.principal/max(row.requested,limit)
        orders=book.offer.loc[row.ids]
        for a in orders.itertuples():
            t=a.entry;s=a.s
            # A trade sold at open has cash for the entire session. Only the executed open matters.
            end=min(hi,a.stop+int(a.style=="close"))
            if t>=end:continue
            usable=P["flag"][t:end,s]&VALID!=0
            c=P["close"][t:end,s]
            l=np.where(usable,price_ranges[s,t:end,0],c)
            h=np.where(usable,price_ranges[s,t:end,1],c)
            o=P["open"][t:end,s]
            lower=np.minimum(np.minimum(o,c),l)
            upper=np.maximum(np.maximum(o,c),h)
            diff=(np.stack([o,lower,upper],axis=1)-c[:,None])*value*.999/1.001/P["open"][t,s]
            gaps[t-lo:end-lo]+=diff
    opening,low,high=(nav[:,None]+gaps).T
    path=np.column_stack([opening,nav]).ravel()
    observed=drawdown(path)
    prior=np.maximum.accumulate(high)
    stress=1.-low/prior
    idx=int(np.argmax(stress))
    assert nav.min()>0. and low.min()>=0.
    assert drawdown(nav)[0]<=observed[0]+1e-10<=stress.max()+2e-10
    return dict(close_dd=drawdown(nav)[0],open_close=observed[0],stress=stress.max(),
                stress_date=q.days[lo+idx],observed_date=q.days[lo+observed[2]//2])


def main():
    q,x=inputs();P=panel()
    samples=np.load(TURNS/"ranges.npy",mmap_mode="r")
    f=read("market_daily");gates=definitions(f)
    rows=[]
    for p in ("test","early","late","full","old","middle"):
        b=Book(q,P,x,p)
        for key,method in [("always","none"),("weak80","none"),("weak80","gap4")]:
            for cap in (1,5):
                def check(t,old,s,exit):
                    return acceptable(t,old,s,exit,P,f,method)
                _,cases,nav,_,_=b.apply(gates[key],5,min_names=cap,guard=check,trace=True)
                score=interval(q,P,b,cases,nav,cap,samples)
                rows.append(dict(period=p,key=key,method=method,bound=cap,**score))
        print(p,flush=True)
        del b
    d=pd.DataFrame(rows)
    d0=d.merge(read("pace").query("cost==0.001"),on=["period","key","method","bound"])
    assert len(d0)==len(d)
    np.testing.assert_allclose(d0.mdd,d0.close_dd,atol=1.e-11)
    save(d,"session_risk")
    print(d.query("period=='test' and bound==5").round(5).to_string(index=False))


if __name__=="__main__":main()
