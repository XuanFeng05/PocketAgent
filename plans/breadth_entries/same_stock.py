"""Same-stock random entry dates and market-adjusted timing comparisons."""
from archive import Market,OUT,np,pd,HORIZONS,COST
from market import market,anchors
from engine import dates,executable
from dense import picks
from session_limits import guard


def row_stats(m,f,h):
    idx=HORIZONS.index(h)
    ret=np.load(OUT/"split_cache"/"carry.npy",mmap_mode="r")[:,idx]
    use=np.load(OUT/"split_cache"/"breadth.npy",mmap_mode="r")[:,0]
    # First-day unavailable and missing-value cases stay in the forecasts at zero /
    # last quoted value. A separate conditional analysis is available in the main test.
    end=np.arange(m.end)+h
    mature=(end<m.end)&~((np.arange(m.end)<m.cut)&(end>=m.cut))
    mu=np.zeros(m.end)
    for lo in range(0,m.end,80):
        gate=use[lo:lo+80]
        mu[lo:lo+80]=np.sum(gate*ret[lo:lo+80],axis=1,dtype=float)/np.maximum(1,gate.sum(1))
    for era in ("old","full","recent"):
        first,last=dates(m,era)
        cases=anchors(f,first,last,h,0,"dual")
        for t in cases:
            guard()
            select=picks(m,t)["discount_q"]
            ids=np.flatnonzero(select)
            if not len(ids):continue
            yr=m.dates[t].year
            start=max(first,m.index(str(yr)+"-01-01"))
            stop=min(last-h,m.index(str(yr+1)+"-01-01"))
            same=(np.arange(m.end)>=start)&(np.arange(m.end)<stop)
            past=(np.arange(m.end)>=max(0,t-h-251))&(np.arange(m.end)<=t-h)
            around=(np.abs(t-np.arange(m.end))<=63)&(np.arange(m.end)>=first)&(np.arange(m.end)<last-h)
            for ref,valid in [
                ("year",same),("near",around),("past",past),("past_stress",past&(f.b.to_numpy()>=.10)),
                ("year_stress",same&(f.b.to_numpy()>=.10)),("nonoverlap",same&(np.abs(t-np.arange(m.end))>=h))]:
                tt=np.flatnonzero(valid&mature)
                if not len(tt):continue
                eligible=use[np.ix_(tt,ids)]>0
                r=ret[np.ix_(tt,ids)].astype(float)
                excess=r-mu[tt,None]
                cnt=eligible.sum(0)
                support=cnt>=(5 if ref.endswith("stress") else 20)
                if not support.any():continue
                rr=np.sum(r,axis=0,where=eligible)/np.maximum(1,cnt)
                wr=((r>0)&eligible).sum(0)/np.maximum(1,cnt)
                edge=np.sum(excess,axis=0,where=eligible)/np.maximum(1,cnt)
                obs=ret[t,ids]
                p=((r<obs)&eligible).sum(0)/np.maximum(1,cnt)
                value=float(obs[support].mean())
                yield dict(t=t,date=m.days[t],h=h,period=era,control=ref,
                    n=len(ids),overlap=support.sum(),fraction=support.mean(),choices=cnt[support].mean(),
                    signal=value,wins=(obs[support]>0).mean(),same=float(rr[support].mean()),
                    same_wins=float(wr[support].mean()),relative=value-rr[support].mean(),
                    neutral=value-mu[t]-edge[support].mean(),percentile=p[support].mean())


def main():
    m=Market()
    f=market(m)
    out=[]
    for h in HORIZONS:
        out.extend(row_stats(m,f,h))
        print(h,len(out),flush=True)
    df=pd.DataFrame(out)
    df.to_csv(OUT/"same_stock_events.csv",index=False)
    g=df.groupby(["period","h","control"])
    q=g.mean(numeric_only=True)
    q["events"]=g.size()
    q["beat"]=g.relative.apply(lambda v:(v>0).mean())
    q["median_relative"]=g.relative.median()
    q["beat_adjusted"]=g.neutral.apply(lambda v:(v>0).mean())
    q.reset_index().to_csv(OUT/"same_stock.csv",index=False)


if __name__=="__main__":main()
