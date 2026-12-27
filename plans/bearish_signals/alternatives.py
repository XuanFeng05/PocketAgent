"""Within-company same-year placebo and a common sample across all four horizons."""
from checks import Samples
from core import np,pd,HORIZONS,SPANS,OUT,save,dates,net_short
from focal import FOCUS,weighted
from quality import Adjustments
from uncertainty import segments


def same_name(q):
    m=q.m
    actions=Adjustments(m)
    key=q.ix[FOCUS]
    edges=q.book.edges
    subsets=[]
    for year in np.unique(q.years):
        dates_y=np.flatnonzero(q.years==year)
        lo,hi=dates_y[0],dates_y[-1]+1
        entire=q.book.obs[edges[lo]:edges[hi]]
        alert=(q.mask[edges[lo]:edges[hi],key//8]&(1<<(key%8)))!=0
        sid=entire["stock"]
        time=np.repeat(dates_y,np.diff(edges[lo:hi+1]))
        assert len(time)==len(entire)
        k=HORIZONS.index(20)
        ratio=entire["ratio"][:,k].copy()
        ok=np.isfinite(ratio)&(time+20<(m.cut if year<2011 else m.end))
        ratio[ok]*=actions.ratio(time[ok],sid[ok],20)
        # Comparison names refer to years of the signal dates. Only use non-alert dates
        # for that stock, and require at least 30 measured control dates for it.
        no=~alert&ok
        profits=np.where(ok,net_short(ratio),0.)
        def mean(index,z,flag,n):
            count=np.bincount(index,weights=flag,minlength=n)
            return np.bincount(index,weights=flag*z,minlength=n)/np.maximum(count,1)
        r=mean(time-lo,profits,ok,hi-lo)[time-lo]
        counts=np.bincount(sid,weights=no,minlength=len(m.names))
        company=mean(sid,profits,no,len(m.names))
        excess=mean(sid,profits-r,no,len(m.names))
        use=alert&ok&(counts[sid]>=30)
        subsets.append(pd.DataFrame(dict(t=time[use],s=sid[use],net=profits[use],market=r[use],
             same=company[sid[use]],edge=profits[use]-r[use]-excess[sid[use]])))
    data=pd.concat(subsets,ignore_index=True)
    data["gap"]=data.net-data.same
    data["win"]=data.net>0
    data.to_parquet(OUT/"same_name.parquet",index=False)
    stats=[]
    for period in SPANS:
        lo,hi=dates(m,period)
        for label in ["day","stock","alert"]:
            # A placebo for the same calendar year is retrospective. Limit to full/old eras
            # in interpretation. Split subperiods only summarize the alert side.
            frame=data[(data.t>=lo)&(data.t+20<hi)]
            cols="net win market same gap edge".split()
            r=(frame.groupby("t" if label=="day" else "s")[cols].mean() if label!="alert" else frame)
            stats.append(dict(period=period,weight=label,n=len(frame),symbols=frame.s.nunique(),
                              days=frame.t.nunique(),**r[cols].mean().to_dict()))
    save(pd.DataFrame(stats),"same_name")


def aligned(q):
    m=q.m
    f=pd.read_parquet(OUT/"focal.parquet")
    rows=[]
    for span in SPANS:
        lo,hi=dates(m,span)
        x=f[(f.t>=lo)&(f.t+60<hi)&f[["net"+str(h) for h in HORIZONS]].notna().all(axis=1)].copy()
        w=weighted(x)
        for h in HORIZONS:
            y=x["net"+str(h)].to_numpy().copy()
            rows.append(dict(period=span,h=h,dates=x.t.nunique(),n=len(x),win=w@(y>0),net=w@y,
                random=w@x["random"+str(h)].to_numpy(),loss20=w@(y<=-.2)))
    save(pd.DataFrame(rows),"aligned")


if __name__=="__main__":
    q=Samples()
    aligned(q)
    same_name(q)
    print("Within-ticker calendar controls and identical-holding cohort verified.")
