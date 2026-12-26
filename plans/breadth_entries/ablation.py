"""One-change and case-deletion stress tests for the frozen signal. No winner selection."""
from archive import np,pd,OUT,HORIZONS,COST,bit
from engine import Study,dates,screen,shock,tradable,executable
from dense import picks,best
from market import anchors,signals
from risk import horizon,drawdown
from session_limits import guard
import time


def low(a,z,q=.20):
    return best(-a["d"],z,int(np.ceil(q*int(z.sum()))))


def variants(m,t):
    a=m.bar[t]
    base=screen(a,"ordinary")
    dip=bit(a,22)
    z=low(a,base)
    x={"locked":z,"all_discounted":dip,"broad_universe":a["valid"]>0,
       "pre_rank":base,"no_price_amount":low(a,dip&~shock(a)),"no_vol_filter":low(a,dip&tradable(a)),
       "no_filters":low(a,dip),"no_B_requirement":low(a,(a["valid"]>0)&~shock(a)&tradable(a)),
       "parent_random":screen(a,"pass")}
    for q in [.05,.1,.15,.20,.25,.3,.4,.5,.75]:
        x[f"q{int(q*100)}"]=low(a,base,q)
    for price in [0,1,2,3,5,10]:
        x[f"price{price}"]=low(a,dip&~shock(a)&(a["px"]>=price)&(a["amt"]>=3e7))
    for amount in [0,10,20,30,50,100,300]:
        x[f"amount{amount}"]=low(a,dip&~shock(a)&(a["px"]>=2)&(a["amt"]>=amount*1e6))
    for q in [.2,.5,.8]:
        amt=np.quantile(a["amt"][a["valid"]>0],q)
        x[f"relative{int(q*100)}"]=low(a,dip&~shock(a)&(a["px"]>=2)&(a["amt"]>=amt))
    for scale in [1,1.5,2,2.5,3,4]:
        x[f"volume{scale}"]=low(a,dip&tradable(a)&(a["vol"]<scale)&~bit(a,86))
    for k in [5,7.5,10,12.5,15,20]:
        x[f"D{k}"]=low(a,(a["valid"]>0)&(a["d"]< -k*.01)&~shock(a)&tradable(a))
    for n in [1,3,5,10,20,30,50,100]:
        x[f"first{n}"]=best(-a["d"],base,n)
    # Direction diagnostics. Keep the universe and timing fixed across quintiles.
    v=np.flatnonzero(base)
    idx=v[np.argsort(a["d"][v],kind="stable")]
    for q in range(5):
        zq=np.zeros(len(a),dtype=bool)
        zq[idx[int(np.ceil(len(idx)*q/5)):int(np.ceil(len(idx)*(q+1)/5))]]=True
        x["band"+str(q+1)]=zq
    # Eliminate likely historical trading frictions without relying on current ST flags.
    for look in [5,20,60]:
        cont=(m.bar[max(0,t-look+1):t+1]["op"]>0).all(0)
        x[f"continuous{look}"]=low(a,base&cont)
    x["non_limit_day"]=low(a,base&(a["move"]>-.095))
    x["no_big_drop"]=low(a,base&(a["move"]>-.048))
    x["avoid_extreme_vol"]=low(a,base&(a["atr"]<.08))
    x["previous_trend"]=low(a,base&(a["r60"]>a["r5"]))
    x["avoid_efi"]=low(a,base&~(bit(a,39)|bit(a,40)|bit(a,49)|bit(a,50)))
    x["rsi30"]=low(a,base&(a["rsi"]<30))
    x["atr3"]=low(a,base&bit(a,30))
    x["no_losing_streak"]=low(a,base&~bit(a,98))
    x["week_down"]=low(a,base&bit(a,1))
    x["week_up"]=low(a,base&bit(a,0))
    assert np.array_equal(x["band1"],z)
    assert np.array_equal(x["price2"],z)
    assert np.array_equal(x["volume3"],z)
    return x


def measure(s,t,h):
    m=s.m
    choices=variants(m,t)
    r=s.mark(t,h)
    cash=r.carry
    curve,_,_=horizon(m,t,h)
    y=curve.T
    actual=choices["locked"]
    baseline=cash[actual].mean() if actual.any() else 0.
    benchmark=cash[m.bar[t]["valid"]>0].mean()
    for key,z in choices.items():
        n=z.sum()
        pos=z&r.ok
        curve_=y[z].mean(0) if n else np.zeros(h)
        ret=curve_[-1]
        yield dict(t=t,date=m.days[t],h=h,rule=key,n=int(n),obs=int(pos.sum()),active=int(n>0),
              overlap=np.count_nonzero(z&actual)/max(1,n),ret=r.ret[pos].mean() if pos.any() else np.nan,
              carry=ret,wins=(cash[z]>0).mean() if n else np.nan,market=benchmark,
              edge=ret-benchmark,increment=ret-baseline,dd=drawdown(1+curve_),mae=min(0,curve_.min()),
              hit=int(ret>0),better=int(ret>baseline+1e-8),bad15=int(drawdown(1+curve_)>.15))


def run():
    s=Study()
    records=[]
    for period in ["full","recent","old"]:
        for h in (20,5,10,60):
            for t in anchors(s.f,*dates(s.m,period),h,0,"dual"):
                guard()
                records.extend(dict(period=period,**r) for r in measure(s,t,h))
            print(period,h,len(records),flush=True)
    d=pd.DataFrame(records)
    d.to_parquet(OUT/"ablation_events.parquet",index=False)
    grp=d.groupby(["period","h","rule"])
    a=grp.mean(numeric_only=True)
    a["events"]=grp.size()
    a["filled_periods"]=grp.active.sum()
    a["q10"]=grp.carry.quantile(.1)
    a["trough"]=grp.mae.min()
    a["worst"]=grp.carry.min()
    a["max_dd"]=grp.dd.max()
    a["median_increment"]=grp.increment.median()
    a["without_best"]=(grp.increment.sum()-grp.increment.max())/(grp.size()-1)
    a.reset_index().to_csv(OUT/"ablation.csv",index=False)


if __name__=="__main__":run()
