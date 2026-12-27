"""Derive comparable *internal* market breadth from the same adjusted research panel.

Do not splice these series with vendor-published breadth snapshots. This archive has
no complete historical ST flags; down-halt proxies are explicitly approximate.
"""
from archive import Market,OUT,np,pd
from engine import dates
from market import market,anchors
from panels import load
from session_limits import guard


def rolling(m,wire=False):
    n=m.end
    counts={k:np.zeros(n,dtype=np.int64) for k in
         "members nh nl ph pl n20 above20 n50 above50 n200 above200 adv dec pairs weak5 strong5 heavy flat".split()}
    fields="members nh nl n20 above20 adv dec pairs weak5 heavy".split()
    if wire:
        lut=np.lib.format.open_memmap(OUT/"internal_components.npy",mode="w+",dtype=np.uint8,
                                      shape=(n,len(fields),len(m.names)))
    def add(k,ok):
        counts[k][:]+=np.count_nonzero(ok,axis=1)
        if wire and k in fields:
            lut[:,fields.index(k),sl]=ok
    # Contiguous market days. For long-history eligibility require a minimum of 200
    # quotes in a complete 250-day market window, including the current date.
    for lo in range(0,len(m.names),96):
        guard()
        sl=slice(lo,lo+96)
        z=m.bar[:,sl]
        pos=z["c"]>0
        c=np.where(pos,z["c"],np.nan)
        nval=pd.DataFrame(pos).rolling(250,min_periods=250).sum().to_numpy()
        age=np.arange(n)[:,None]-np.argmax(pos,axis=0)[None,:]
        enough=pos&(nval>=200)&(age>=249)
        jumps=pd.DataFrame(z["blocked"]).rolling(250,min_periods=1).max().to_numpy()
        enough &= jumps==0
        # If an archived series restarts from another base, block the transition.
        enough[m.cut:m.cut+249,:] &= ~z[m.cut-1,:]["blocked"].astype(bool)
        add("members",enough)
        def prior(vals,high):
            d=pd.DataFrame(vals).rolling(249,min_periods=199)
            return (d.max() if high else d.min()).shift(1).to_numpy()
        add("nh",enough&(c>prior(c,True)))
        add("nl",enough&(c<prior(c,False)))
        add("ph",enough&(z["h"]>prior(np.where(pos,z["h"],np.nan),True)))
        add("pl",enough&(z["l"]<prior(np.where(pos,z["l"],np.nan),False)))
        for w in (20,50,200):
            mean=pd.DataFrame(c).rolling(w,min_periods=w).mean().to_numpy()
            active=pos&np.isfinite(mean)
            add("n"+str(w),active);add("above"+str(w),active&(c>mean))
        consecutive=pos&np.roll(pos,1,axis=0)
        consecutive[0]=False
        move=z["move"]
        add("pairs",consecutive)
        add("adv",consecutive&(move>1e-7));add("dec",consecutive&(move< -1e-7))
        add("weak5",consecutive&(move<=-.05));add("strong5",consecutive&(move>=.05))
        width=np.where(m.star[sl][None,:]|((m.days[:,None]>="2020-08-24")&m.gem[sl][None,:]),.195,.095)
        add("heavy",consecutive&(move<=-width))
        add("flat",pos&(z["h"]==z["l"]))
        if lo%960==0:print("breadth",lo,flush=True)
    if wire:lut.flush()
    f=market(m)
    q=pd.DataFrame(counts)
    q.insert(0,"date",m.days)
    for col in ["b","a","r","below","inc","ret","strength"]:q[col]=f[col]
    q["adl"]=(q.adv-q.dec).cumsum()
    q["pct"]=100*q.adv/q.pairs.replace(0,np.nan)
    q["decline5"]=100*q.weak5/q.pairs.replace(0,np.nan)
    q["heavy_pct"]=100*q.heavy/q.pairs.replace(0,np.nan)
    for w in (20,50,200):
        q["ma"+str(w)]=100*q["above"+str(w)]/q["n"+str(w)].replace(0,np.nan)
    q["nl_fraction"]=100*q.nl/q.members.replace(0,np.nan)
    q["net"]=100*(q.nh-q.nl)/q.members.replace(0,np.nan)
    q["net_intraday"]=100*(q.ph-q.pl)/q.members.replace(0,np.nan)
    q["hl10"]=(100*q.nh/(q.nl+q.nh).replace(0,np.nan)).rolling(10).mean()
    # Country-level reconstruction uses a share rather than an absolute count
    # as the listed universe grew. The actual published ice signal remains separate.
    q["p10"]=q.pct.shift().rolling(250).quantile(24/249,interpolation="nearest")
    q["h90"]=q.heavy_pct.shift().rolling(250).quantile(225/249,interpolation="nearest")
    q["stress"]=(q.pct<=q.p10)&(q.heavy_pct>=q.h90)&(q.heavy>=1)
    q.to_csv(OUT/"internals.csv",index=False)
    return q


def overlap(m,f):
    cases=[]
    for period in ["full","old","recent"]:
        l,r=dates(m,period)
        for h in (5,10,20,60):
            day=load(h,period=="old")
            lookup=day.query("group=='discount_q'").set_index("t")
            comp=day.query("group=='market'").set_index("t")
            ts=anchors(f,l,r,h,0,"dual")
            for t in ts:
                cases.append(dict(period=period,h=h,t=t,date=m.days[t],
                    n=lookup.at[t,"n"],carry=lookup.at[t,"carry"],benchmark=comp.at[t,"carry"],
                    edge=lookup.at[t,"carry"]-comp.at[t,"carry"],net=f.net.iat[t],stress=f.stress.iat[t],
                    ma20=f.ma20.iat[t],ma50=f.ma50.iat[t],ma200=f.ma200.iat[t],
                    adl=f.adl.iat[t]-f.adl.iat[max(0,t-10)],low=f.nl_fraction.iat[t],hl10=f.hl10.iat[t]))
        load.cache_clear()
    events=pd.DataFrame(cases)
    events.to_csv(OUT/"internals_events.csv",index=False)
    rows=[]
    for (period,h),x in events.groupby(["period","h"]):
        for name,take in {"all":x.n>=0,"nhnl05":x.net<=-5,"nhnl10":x.net<=-10,
           "nhnl15":x.net<=-15,"nhnl20":x.net<=-20,"stress":x.stress,"above20":x.ma20<20,
           "above50":x.ma50<20,"above200":x.ma200<20,"nhnl_stress":(x.net<=-10)&x.stress,
           "adl":x.adl<0,"hl10":x.hl10<30}.items():
            z=x[take]
            if not len(z):continue
            rows.append(dict(period=period,h=h,rule=name,total=len(x),used=len(z),ret=z.carry.mean(),
                         market=z.benchmark.mean(),edge=z.edge.mean(),cash=z.carry.sum()/len(x),
                         delta=z.carry.sum()/len(x)-x.carry.mean(),hit=(z.carry>0).mean(),
                         unselected=x[~take].carry.mean(),worst=z.carry.min()))
    pd.DataFrame(rows).to_csv(OUT/"internals_effect.csv",index=False)


if __name__=="__main__":
    import sys
    m=Market()
    q=rolling(m,"--wire" in sys.argv)
    overlap(m,q)
    print(q.tail(1).to_string(index=False))
