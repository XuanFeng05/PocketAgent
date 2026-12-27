"""Causal clock comparison. No knowledge of how long a panic or a calendar year lasts.

The randomized clocks are diagnostics only. Compute exact marginal inclusion probabilities,
not one random realization and not an executable trading recommendation.
"""
from panels import load
from archive import np,pd,Market,OUT,HORIZONS
from market import market,signals
from engine import dates


def take_probability(prob,h):
    """At most one prior hit in [t-h+1, t-1]. These events are mutually exclusive."""
    if h<1 or np.any((prob<0)|(prob>1)):raise ValueError("invalid horizon/probabilities")
    taken=np.zeros(len(prob))
    locked=0.
    for i,p in enumerate(prob):
        if i>=h:locked-=taken[i-h]
        if not -1e-10<=locked<=1+1e-10:raise ArithmeticError("overlapping probabilities")
        taken[i]=p*np.clip(1-locked,0,1)
        locked+=taken[i]
    return taken


def plans(f):
    b=signals(f,"base",.20)
    dual=signals(f,"dual")
    result={}
    for label,condition in (("b20",b),("dual",dual)):
        c=condition.astype(float)
        for divisor in (1,2,3,5):
            result[(label,f"each{divisor}")]=c/divisor
        for length in (2,3,5):
            result[(label,f"run{length}")]=pd.Series(c).rolling(length).min().fillna(0).to_numpy()
        result[(label,"narrowing")]=c*f.b.diff().lt(0).to_numpy()
    return result


def generate():
    m=Market();calendar=market(m)
    all_rules=plans(calendar)
    rows=[];parts=[]
    for h in HORIZONS:
        for period in ("full","old","recent","early","middle","late"):
            left,right=dates(m,period)
            ledger=load(h,period=="old")
            stop=right-h
            # Do not shift the clock using the eventual number of qualifying sessions.
            days=np.arange(left,stop)
            idx=ledger[(ledger.group=="discount_q")&(ledger.t>=left)&(ledger.t<stop)].set_index("t")
            mx=ledger[ledger.group.eq("market")].set_index("t")
            for (gate,policy),probabilities in all_rules.items():
                mass=take_probability(probabilities[left:stop],h)
                positions=days[mass>0]
                w=mass[mass>0]
                if not len(positions):
                    rows.append(dict(period=period,h=h,gate=gate,policy=policy,
                                     expected=0,opportunities=0,sum_carry=0.,sum_cash=0.,sum_excess=0.))
                    continue
                signal=idx.loc[positions];control=mx.loc[positions]
                ret=signal.carry.to_numpy();cash=signal.cash.to_numpy()
                inc=ret-control.carry.to_numpy()
                assert np.isfinite(ret).all()
                expected=w.sum()
                avg=lambda v:float(w@np.asarray(v,dtype=float)/expected)
                rows.append(dict(period=period,h=h,gate=gate,policy=policy,expected=expected,opportunities=len(w),
                   carry=avg(ret),market=avg(control.carry),excess=avg(inc),sum_carry=w@ret,
                   cash=avg(cash),sum_cash=w@cash,win_dates=avg(ret>0),beat=avg(inc>0),
                   dates_down10=avg(ret<-.10),sum_excess=w@inc))
                for t,v,y in zip(positions,w,ret):
                    parts.append(dict(period=period,h=h,gate=gate,policy=policy,t=t,date=m.days[t],p=v,carry=y))
        load.cache_clear()
    d=pd.DataFrame(rows)
    primary=d[(d.gate=="dual")&(d.policy=="each1")].set_index(["period","h"])
    d=d.join(primary[["expected","carry"]],on=["period","h"],rsuffix="_base")
    d["equiv"]=d.sum_carry/d.expected_base
    d["equiv_diff"]=d.equiv-d.carry_base
    d["edge_equiv"]=d.sum_excess/d.expected_base
    d.to_csv(OUT/"causal_clocks.csv",index=False)
    pd.DataFrame(parts).to_parquet(OUT/"clock_probabilities.parquet",index=False)
    base=pd.read_csv(OUT/"risk.csv")
    for k in ("full","old","recent"):
        b=base[(base.period==k)&(base.h==20)&(base.gate=="dual")&(base.group=="discount_q")].iloc[0]
        r=primary.loc[(k,20)]
        assert abs(b.carry-r.carry)<1e-8 and abs(b.events-r.expected)<1e-8
    print("Clock probabilities checked",len(d),len(parts))


if __name__=="__main__":generate()
