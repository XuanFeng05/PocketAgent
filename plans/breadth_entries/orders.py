"""Next-session and short-lived entry instructions, no exit logic or portfolio sizing.

Only one price trigger can fill for a stock, so daily high/low ordering is irrelevant.
A cross, not equality, is required for intraday fills. Model and data limitations in README.
"""
from archive import np,pd,OUT,HORIZONS,COST,bit,Market
from engine import dates,executable
from risk import horizon,drawdown
from market import anchors,market
from dense import picks
from session_limits import guard


ORDERS={
 "open":("open",0),"close":("close",0),
 "open_cap2":("cap",.02),"open_cap1":("cap",.01),"open_flat":("cap",0.),
 "at_close":("limit",0.),"down1":("limit",-.01),"down2":("limit",-.02),
 "up1":("limit",.01),"up2":("limit",.02),
 "pull025":("atr",.25),"pull05":("atr",.5),"pull1":("atr",1),
 "pull15":("atr",1.5),"at_low":("atlow",0.),"at_high":("stop_high",0.),
 "recover":("stop",0.),"rise025":("stop",.25),"rise05":("stop",.5),
}
PERSIST={"at_close","down1","down2","pull025","pull05","pull1","at_low","at_high","recover","rise05"}


def orders_for(m,t,idx,max_len=5):
    """Conditional on an order at t; quantity and selected names are never revised."""
    signal=m.bar[t,idx]
    triggers={}
    for offset in range(1,max_len+1):
        j=t+offset
        q=m.bar[j,idx]
        available=q["op"]>0
        op=q["op"]
        unit=np.divide(q["o"],op,where=available,out=np.ones(len(q)))
        upper=m.star[idx]|(m.gem[idx]&(m.days[j]>="2020-08-24"))
        vmax=np.floor(op/(1+q["gap"])*np.where(upper,120.,110.)+.5000001)/100
        prior=signal["c"]/unit
        per=signal["atr"]*prior
        raw_low=q["l"]/unit
        raw_high=q["h"]/unit
        for name,(kind,value) in ORDERS.items():
            if offset>1 and name not in PERSIST:continue
            opened,price=triggers.setdefault(name,(np.zeros(len(idx),dtype="i2"),np.zeros(len(idx))))
            avail=available&(opened==0)
            if kind=="open":
                costs=op
                cross=op<vmax-1e-7
            elif kind=="close":
                costs=q["px"]
                cross=costs<vmax-1e-7
            elif kind=="cap":
                costs=op
                cross=(op<=prior*(1+value)+1e-7)&(op<vmax-1e-7)
            elif kind in ("limit","atr","atlow"):
                resting={"limit":prior*(1+value),"atr":prior-per*value,
                         "atlow":signal["l"]/unit}[kind]
                target=np.floor(100*resting+1e-7)/100
                # A higher opening can reach the bid later but merely touching the bid is insufficient.
                cross=((op<=target+1e-7)&(op<vmax-1e-7))|((op>target+1e-7)&(raw_low<target-1e-7)&(target<vmax-1e-7))
                costs=np.minimum(target,op)
            elif kind in ("stop","stop_high"):
                raw=signal["h"]/unit if kind=="stop_high" else prior+per*value
                trigger=np.floor(raw*100+1e-7)/100+.01
                # Crossing a stop pays one extra tick intraday, or the gap-open price.
                costs=np.where(op>=trigger-1e-7,op,trigger+.01)
                cross=(raw_high>=costs-1e-7)&(costs<vmax-1e-7)
            else:raise ValueError(kind)
            fill=avail&cross&(costs>0)
            assert np.all(raw_low[fill]<=costs[fill]+1e-6) and np.all(raw_high[fill]>=costs[fill]-1e-6)
            opened[fill]=offset
            price[fill]=costs[fill]*unit[fill]
        if offset in (1,3,5):
            for name,(days,prices) in triggers.items():
                if offset>1 and name not in PERSIST:continue
                yield name,offset,days.copy(),prices.copy()


def returns(m,t,h,idx,days,entry):
    q=m.bar[t+1:t+1+h,idx]
    d=np.arange(1,h+1,dtype="i2")[:,None]
    after=(days>0)&(d>=days)
    known=(q["c"]>0)&after
    seq=np.maximum.accumulate(np.where(known,d,0),axis=0)
    last=q["c"][np.maximum(0,seq-1),np.arange(len(days))]
    inactive=(q["blocked"]>0).cumsum(0)>0
    path=np.where(after,last/np.where(entry>0,entry,1.)*COST-1,0.)
    path[inactive&after]=-1.
    good=known[-1]&~inactive[-1]
    return path,good


def run_one(m,t,h):
    p=picks(m,t)
    ix=np.flatnonzero(p["discount_q"])
    if not len(ix):return
    reference,_,ok=horizon(m,t,h)
    ref=reference[-1,ix]
    for name,expiry,delay,entry in orders_for(m,t,ix,min(5,h)):
        if expiry>=h:continue
        z,valid=returns(m,t,h,ix,delay,entry)
        if name=="open":
            assert np.allclose(z,reference[:,ix],atol=1e-9) and np.array_equal(valid,ok[ix])
        x=z[-1];picked=delay>0
        net=x.mean()
        path=z.mean(axis=1)
        gain=((x-ref)*picked).mean()
        missed=(ref*~picked).mean()
        assert abs(net-ref.mean()-gain+missed)<1.e-9
        yield dict(t=t,date=m.days[t],h=h,order=name,expiry=expiry,n=len(ix),fills=int(picked.sum()),
            rate=picked.mean(),observed=valid.sum(),lag=delay[picked].mean() if picked.any() else np.nan,
            conditional=x[valid].mean() if valid.any() else np.nan,
            wins=(x[valid]>0).mean() if valid.any() else np.nan,
            carry=net,hit=int(net>0),baseline=ref.mean(),impact=net-ref.mean(),
            opportunity=missed,price_gain=gain,avoided=((ref<0)&~picked).mean(),lost=((ref>0)&~picked).mean(),
            dd=drawdown(1+path),dip=min(0,path.min()),loss=(x<-.1).mean())


def main():
    m=Market();f=market(m)
    rows=[]
    for era in ("full","old","recent"):
        for h in HORIZONS:
            for t in anchors(f,*dates(m,era),h,0,"dual"):
                guard()
                rows.extend(dict(period=era,**r) for r in run_one(m,t,h))
            print(era,h,len(rows),flush=True)
    x=pd.DataFrame(rows)
    x.to_parquet(OUT/"order_events.parquet",index=False)
    g=x.groupby(["period","h","order","expiry"])
    df=g.mean(numeric_only=True)
    df["events"]=g.size()
    df["median_impact"]=g.impact.median()
    df["better"]=g.impact.apply(lambda s:(s>1e-8).mean())
    df["worst"]=g.carry.min()
    df["max_dd"]=g.dd.max()
    df["without_best"]=(g.impact.sum()-g.impact.max())/(g.size()-1)
    df.reset_index().to_csv(OUT/"orders.csv",index=False)


if __name__=="__main__":main()
