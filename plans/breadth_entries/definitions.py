"""Independent smoothing and universe choices. Only change one aspect of the rule at a time."""
from archive import Market,OUT,np,pd,HORIZONS,bit
from market import market
from engine import dates,shock,tradable
from dense import best
from session_limits import guard
from collections import defaultdict


def alternate(m):
    """Causal signal definitions; update moving averages on observed bars only.

    For comparisons, all alternate averages warm since 1997. Use 1998 onwards for
    these variants. Exclude day zero of observations of restarted archive sequences.
    """
    n=len(m.names)
    periods=[13,20,26,34,50]
    days=[5,10,20,26,40,60]
    ema={w:np.full(n,np.nan) for w in periods}
    prev=np.zeros((61,n));sums={w:np.zeros(n) for w in periods}
    row=np.arange(n)
    count=np.zeros(n,dtype=np.int32)
    for t in range(m.end):
        if not t%100:guard()
        a=m.bar[t];c=a["c"]
        ok=c>0
        first=ok&(count==0)
        x={}
        for w in periods:
            z=ema[w]
            z[first]=c[first]
            z[ok]+=(c[ok]-z[ok])*(2/(w+1))
            x["EMA"+str(w)]=z
            sums[w][ok]+=c[ok]-prev[(count-w)%61,row][ok]
            x["SMA"+str(w)]=np.where(count+1>=w,sums[w]/w,np.nan)
        for w in days:
            x["R"+str(w)]=prev[(count-w)%61,row]
        prev[count[ok]%61,row[ok]]=c[ok]
        count[ok]+=1
        yield t,x,count
        bad=a["blocked"]>0
        if t+1==m.cut:
            # The short panel starts again in 2011 for histories quarantined before 2011.
            bad=bad|(m.bar[m.cut-1]["blocked"]>0)
        if bad.any():
            count[bad]=0
            prev[:,bad]=0
            for w in periods:sums[w][bad]=0


def basket(ret,keep,market):
    if not keep.any():return dict(n=0,cash=0.,win=np.nan,market=market,edge=np.nan)
    return dict(n=int(keep.sum()),cash=ret[keep].mean(),win=(ret[keep]>0).mean(),market=market,
                edge=ret[keep].mean()-market)


def daily(m,t,lines,count,returns):
    a=m.bar[t]
    u=a["valid"]>0
    c=a["c"]
    base=tradable(a)&~shock(a)&u
    ref=bit(a,22)
    atr=bit(a,30)
    atrval=a["atr"]*c
    original=base&ref
    k=int(np.ceil(original.sum()*.20))
    seed=best(-a["d"],original,k)
    b=ref.sum()/u.sum()
    j=atr.sum()/u.sum()
    choices={}
    for name,line in lines.items():
        finite=(line>0)&np.isfinite(line)
        with np.errstate(divide="ignore",invalid="ignore"):
            d=(c/line-1).astype("f4")
        discounted=c<.9*line
        z=(c<line-3*atrval)
        usable=finite&u
        if not usable.any():continue
        pool=base&finite&discounted
        x=discounted[usable].mean()
        y=z[usable].mean()
        active=x>=.20 and y>=.10
        # Separate a new definition of the market clock from a change in entry ranking.
        if active:
            choices[(name,"own")]=best(-d,pool,int(np.ceil(pool.sum()*.2)))
            choices[(name,"clock")]=seed
        if b>=.20 and j>=.10:
            choices[(name,"screen")]=best(-d,pool,int(np.ceil(pool.sum()*.2)))
            choices[(name,"rank")]=best(-d,original,k)
    if b>=.2 and j>=.10:choices[("original","locked")]=seed
    # Breadth stress includes one-price sessions and older volume-only observations.
    for name,elig in [("all_quotes",(a["px"]>0)&(count>=130)),("liquid",u&tradable(a)),
                      ("all_main",u&(m.board==0)),("without_small",u&(a["amt"]>=1e8)),
                      ("above5",u&(a["px"]>=5)),("mature",u&(count>=500))]:
        if elig.sum()<50:continue
        if ((a["d"][elig]<-.10).mean()>=.20 and (a["z"][elig]<-3).mean()>=.10):
            choices[(name,"universe")]=seed
    if not choices:return
    for hi,h in enumerate(HORIZONS):
        if (t<m.cut and t+h>=m.cut) or t+h>=m.end:continue
        r=returns[t,hi]
        mr=r[u].mean()
        for (name,kind),z in choices.items():
            yield dict(t=t,h=h,name=name,kind=kind,date=m.days[t],overlap=(seed&z).sum()/max(1,z.sum()),
                       **basket(r,z,mr))


def run():
    m=Market()
    out=OUT/"definitions"
    out.mkdir(exist_ok=True)
    returns=np.load(OUT/"split_cache"/"carry.npy",mmap_mode="r")
    parts=[];records=[]
    for t,x,count in alternate(m):
        if m.days[t]>="1998-01-01":
            records.extend(daily(m,t,x,count,returns))
        if t==m.end-1 or m.days[t+1][:4]!=m.days[t][:4]:
            if records:
                part=pd.DataFrame(records)
                part.to_parquet(out/f"{m.days[t][:4]}.parquet",index=False)
                print(m.days[t],len(records),flush=True)
                parts.append(part)
                records=[]
    d=pd.concat(parts,ignore_index=True)
    samples=[]
    for period,start,end in [("old",m.index("1998"),m.cut),("full",m.cut,m.end),
                             ("recent",m.index("2022-11-28"),m.end)]:
        subset=d[(d.t>=start)&(d.t+d.h<end)]
        for (h,name,kind),g in subset.groupby(["h","name","kind"]):
            cur=start
            seq=[]
            for row in g.sort_values("t").itertuples():
                if row.t<cur:continue
                seq.append(row.Index);cur=row.t+h
            if not seq:continue
            v=g.loc[seq]
            samples.append(dict(period=period,name=name,kind=kind,h=h,events=len(v),active=(v.n>0).sum(),
                         n=v.n.mean(),overlap=v.overlap.mean(),ret=v.cash.mean(),wins=v.win.mean(),
                         market=v.market.mean(),edge=v.edge.mean(),hit=(v.cash>0).mean(),worst=v.cash.min(),
                         median=v.cash.median(),beat=(v.edge>0).mean()))
    z=pd.DataFrame(samples)
    z.to_csv(OUT/"definitions.csv",index=False)


if __name__=="__main__":run()
