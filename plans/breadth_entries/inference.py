"""Market windows, clustered uncertainty and an exact same-calendar random-date comparison."""
from panels import load,Market,market,dates,anchors,GATES,np,pd,OUT,HORIZONS
from session_limits import guard
import sys

FOCAL="discount_q"


def rademacher(x):
    """All sign partitions by year; uncentered self-normalized differences under the sharp null.
    The same flips apply to the entire strategy family. Symmetry and year-independence are
    assumptions for this diagnostic, not guarantees in an overlapping market history.
    """
    k=x.shape[0]
    assert 0<k<=20
    y=x/np.maximum(np.sqrt((x*x).sum(axis=0)),1e-30)
    obs=np.abs(y.sum(0))
    hits=np.zeros(x.shape[1])
    maxima=[]
    # Symmetric two-sided tests: fix the last sign positive.
    for j in range(0,2**(k-1),512):
        signs=1.-2*((np.arange(j,min(j+512,2**(k-1)))[:,None]>>np.arange(k))&1)
        test=np.abs(signs@y)
        hits+=(test>=obs-1e-10).sum(0)
        maxima.extend(test.max(1))
    mx=np.sort(maxima)
    return hits/len(mx),1.-np.searchsorted(mx,obs-1e-10)/len(mx)


def omnibus(m,f,period):
    """Explore all complete selection contrasts across gates, not just the winning rows."""
    old=period=="old"
    frames=[];stats=[]
    first,last=dates(m,period)
    years=sorted(set(m.dates.year[first:last]))
    for h in HORIZONS:
        v=load(h,old)
        for gate,(key,level) in GATES.items():
            guard()
            ts=anchors(f,first,last,h,0,key,level)
            x=v[v.t.isin(ts)]
            # A sparse group whose empty/ignored events vanished must not count as skilled.
            # Only groups populated on at least 90% of that gate's dates enter this diagnostic.
            for ref in ("market","normal"):
                pivot=x.pivot(index="t",columns="group",values="cash").reindex(ts)
                active=x.pivot(index="t",columns="group",values="marked").reindex(ts)>0
                full=(pivot.notna().all(0)&(active.mean(0)>=.9))
                if ref not in full.index or not full[ref] or len(ts)<15:continue
                diff=(pivot.loc[:,full].drop(columns=[ref])).sub(pivot[ref],axis=0)
                diff=diff.loc[:,diff.abs().sum()>1e-8]
                yr=diff.groupby(m.dates[ts].year).sum().reindex(years,fill_value=0)
                frames.append(yr.to_numpy())
                for col in yr.columns:
                    stats.append(dict(period=period,h=h,gate=gate,group=col,reference=ref,n=len(ts),
                       mean=diff[col].mean(),probability=(diff[col]>0).mean(),median=diff[col].median()))
        load.cache_clear()
    result=pd.DataFrame(stats)
    arr=np.concatenate(frames,axis=1)
    p,adj=rademacher(arr)
    result["p_pair"]=p;result["p_family"]=adj
    return result


def resample(frame,period,h,seed,draws=50000):
    """Preserve entire calendar years and adjacent years in circular two-year blocks."""
    metrics=["ret","edge","wins","wingap","peeredge","gain_normal","win_normal","cash",
             "carry","writeoff","strict_gap","clean_gap","clip_gap","costly","nextclose","late",
             "beat","hit","dd","opp"]
    a=frame.copy()
    a["beat"]=(a.edge>0).astype(float)
    a["hit"]=(a.ret>0).astype(float)
    a["opp"]=a.ret-a.anti
    yr=pd.to_datetime(a.date).dt.year
    years=np.arange(yr.min(),yr.max()+1)
    g=a.groupby(yr)
    t=g[metrics].sum().reindex(years,fill_value=0).to_numpy()
    n=g[metrics].count().reindex(years,fill_value=0).to_numpy()
    k=len(t)
    rng=np.random.default_rng(seed)
    starts=rng.integers(0,k,(draws,(k+1)//2))
    idx=np.stack((starts,(starts+1)%k),axis=2).reshape(draws,-1)[:,:k]
    counts=np.zeros((draws,k),dtype=np.int16)
    for j in range(k):counts[np.arange(draws),idx[:,j]]+=1
    den=counts@n
    z=np.divide(counts@t,den,out=np.full_like(den,np.nan,dtype=float),where=den>0)
    q=np.nanquantile(z,[.025,.975],axis=0)
    omg=a[metrics].mean()
    jack=(t.sum(0)-t)/(n.sum(0)-n)
    return [dict(period=period,h=h,metric=x,n=int(n[:,i].sum()),mean=omg[x],lo=q[0,i],hi=q[1,i],
         leave_year_min=jack[:,i].min(),leave_year_max=jack[:,i].max()) for i,x in enumerate(metrics)]


def build_intervals():
    frames=[]
    r=pd.read_csv(OUT/"risk_events.csv")
    r=r[(r.group==FOCAL)&(r.gate=="dual")]
    for tag in ("","past_"):
        part=pd.read_parquet(OUT/(tag+"windows.parquet"))
        for period in (["old"] if tag else ["full","recent"]):
            for h in HORIZONS:
                a=part[(part.period==period)&(part.h==h)&(part.gate=="dual")]
                z=a[a.group==FOCAL].copy()
                z["anti"]=z.t.map(a[a.group=="discount_bottom"].set_index("t").ret)
                b=r[(r.period==period)&(r.h==h)].set_index("t")
                for key in ("costly","late","nextclose","dd"):
                    z[key]=z.t.map(b[key])
                frames.extend(resample(z,period,h,72600+h))
    return pd.DataFrame(frames)

def calendar_draws(allowed,h,rng,draws):
    """Uniform over ordered date tuples satisfying the same slot constraints and spacing.

    Dynamic programming counts valid completions. Row scaling by a common constant
    does not change probabilities. Uses inverse survival functions for sampling.
    """
    k,length=allowed.shape
    cdf=np.zeros((k,length+h+1),float)
    for j in range(k-1,-1,-1):
        mass=allowed[j].astype(float)
        if j+1<k:mass*=cdf[j+1,h:h+length]
        cdf[j,:length]=mass[::-1].cumsum()[::-1]
        if cdf[j,0]<=0:raise ValueError("No schedules")
        cdf[j]/=cdf[j,0]
    start=np.zeros(draws,dtype=int)
    result=np.empty((k,draws),dtype=np.int32)
    for j in range(k):
        z=rng.random(draws)*cdf[j,start]
        ix=np.searchsorted(-cdf[j],-z,side="right")-1
        assert (ix>=start).all() and (ix<length).all() and allowed[j,ix].all()
        result[j]=ix
        start=ix+h
    return result


def timing_null(m,f,period,h,draws=50000):
    left,right=dates(m,period)
    d=load(h,period=="old")
    t=np.array(anchors(f,left,right,h,0,*GATES["dual"]),int)
    pool=d[(d.t>=left)&(d.t+h<right)]
    market=pool[pool.group=="market"].set_index("t").sort_index()
    x=pool[pool.group==FOCAL].set_index("t").sort_index()
    rows=[]
    for i,(label,elig) in enumerate([
        ("any_day",market.index),("quarter",market.index),
        ("b10",market.index[f.b.to_numpy()[market.index]>=.10]),
        ("b20",market.index[f.b.to_numpy()[market.index]>=.20])]):
        idx=elig.to_numpy()
        assert np.isin(t,idx).all()
        # Work on a complete trading-day grid. Spacing measured on the true clock.
        ranks=m.dates.year.to_numpy() if label!="quarter" else m.dates.year.to_numpy()*4+m.dates.quarter.to_numpy()
        allowed=(ranks[t,None]==ranks[None,:])&np.isin(np.arange(m.end),idx)[None,:]
        simulations=calendar_draws(allowed,h,np.random.default_rng(7011+100*h+i),draws)
        for kind in (["market"] if label in ("any_day","quarter") else ["market","signal","edge"]):
            if kind=="market":
                v=market.cash.reindex(range(m.end)).to_numpy()
            else:
                v=x.cash.reindex(range(m.end)).to_numpy()
                if kind=="edge":v-=market.cash.reindex(range(m.end)).to_numpy()
            actual=v[t].mean()
            sampled=v[simulations].mean(0)
            assert np.isfinite(sampled).all()
            rows.append(dict(period=period,h=h,control=label,kind=kind,events=len(t),pool=len(idx),
              actual=actual,random=sampled.mean(),difference=actual-sampled.mean(),
              lower=np.quantile(sampled,.025),upper=np.quantile(sampled,.975),
              prob_ge=(np.count_nonzero(sampled>=actual-1e-12)+1)/(draws+1)))
    return rows


def main():
    m=Market();f=market(m)
    test=pd.concat([omnibus(m,f,period) for period in ("full","old")],ignore_index=True)
    test.to_csv(OUT/"family_check.csv",index=False)
    print("selection family",len(test),flush=True)
    build_intervals().to_csv(OUT/"intervals.csv",index=False)
    print("two-year blocks done",flush=True)
    rows=[]
    for period in ("full","old","recent"):
        for h in HORIZONS:
            rows.extend(timing_null(m,f,period,h))
        print(period,flush=True)
    pd.DataFrame(rows).to_csv(OUT/"calendar_null.csv",index=False)


if __name__=="__main__":main()
