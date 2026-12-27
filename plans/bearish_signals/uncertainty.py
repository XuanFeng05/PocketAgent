"""Paired inference. Resample MARKET DAYS in contiguous blocks, never i.i.d. stocks."""
from core import OUT, np, pd, HORIZONS, SPANS, dates, save
from study import windows, sample_keys, locked
from matrix import Matrix, C
from inference import rademacher


def segments(daily,k,draws=10000):
    """Circular moving blocks with missing signal dates explicit in the clock."""
    n=len(daily)
    original=np.nanmean(daily,axis=0)
    valid=np.isfinite(daily[:,0])
    x=np.column_stack([np.nan_to_num(daily),valid])
    acc=np.r_[np.zeros((1,x.shape[1])),np.cumsum(np.vstack([x,x]),axis=0)]
    v=np.random.default_rng(208952+n+k)
    draws_ix=v.integers(n,size=(draws,(n+k-1)//k))
    lengths=np.full(draws_ix.shape[1],k)
    lengths[-1]=n-(len(lengths)-1)*k
    totals=(acc[draws_ix+lengths]-acc[draws_ix]).sum(1)
    totals=totals[totals[:,-1]>0]
    mu=totals[:,:-1]/totals[:,[-1]]
    bounds=np.quantile(mu,[.025,.975],axis=0)
    return original,bounds,len(mu)


def raw(q,ix,h,cols):
    a=q.x[ix[:,None],cols[None,:],HORIZONS.index(h)]
    n=a[:,:,C["n"]]
    b=q.x[ix,0,HORIZONS.index(h)]
    base=b[:,C["net"]]/b[:,0]
    win=b[:,C["win"]]/b[:,0]
    n=np.where(n>0,n,np.nan)
    net=a[:,:,C["net"]]/n
    wr=a[:,:,C["win"]]/n
    return np.stack([net,net-base[:,None],net-a[:,:,C["peer"]]/n,wr,wr-win[:,None]],axis=2)


def blocks(q,chosen):
    rows=[]; per_year=[]
    fields=["net","alpha","style","win","adv_win"]
    candidates=sample_keys(chosen)
    stress=np.load(OUT/"stress_paths.npz")
    st=stress["values"][1]
    sn=stress["keys"].tolist()
    loc={k:i for i,k in enumerate(stress["fields"].tolist())}
    assert sn==candidates
    for span in SPANS:
        for h in HORIZONS:
            t=q.times(span,h)
            x=raw(q,t,h,q.ids(candidates))
            # Note: current embargo on joint tests is calendar-based. The event clock
            # is held fixed even when the two-year blocks are recombined.
            for clock,keys in (("daily",candidates),("dual",["mirror"]),("inverse",["inverse"]),("cooldown",candidates)):
                ix=t if clock in ("daily","cooldown") else windows(q,span,h,clock)
                if not len(ix):continue
                for key in keys:
                    j=candidates.index(key)
                    values=np.full((len(t),len(fields)),np.nan)
                    if clock=="cooldown":
                        a=st[t,j,HORIZONS.index(h)]
                        n=a[:,loc["n"]]
                        def mean(k):return a[:,loc[k]]/np.where(n>0,n,np.nan)
                        r=mean("net");w=mean("win")
                        values[:]=np.stack([r,r-mean("random"),r-mean("peer"),w,w-mean("random_win")],axis=1)
                    else:values[ix-t[0]]=x[ix-t[0],j]
                    f=np.isfinite(values[:,0])
                    n=f.sum()
                    if n<2:continue
                    y=q.years[t]
                    a=values[f]
                    years=np.unique(y[f])
                    yearmeans=np.array([values[(y==yr)&f].mean(0) for yr in years])
                    drop=[values[(y!=yr)&f].mean(0) for yr in years if np.any((y!=yr)&f)]
                    if span in ("old","full"):
                        for yr,yrmean in zip(years,yearmeans):
                            per_year.append(dict(period=span,year=yr,clock=clock,key=key,h=h,
                                dates=int((f&(y==yr)).sum()),**dict(zip(fields,yrmean))))
                    sizes=(60,120,250) if span in ("full","late") and key in {"mirror","inverse",chosen[h]} else (120,)
                    for block in sizes:
                        mu,ci,count=segments(values,block)
                        stats=dict(period=span,key=key,clock=clock,h=h,block=block,draws=count,
                            dates=n,years=len(years),p10=np.quantile(a[:,0],.10),med=np.median(a[:,0]),
                            min_date=q.m.days[t[f][a[:,0].argmin()]],max_date=q.m.days[t[f][a[:,0].argmax()]])
                        for a0,k in enumerate(fields):
                            stats[k]=mu[a0];stats[k+"_lo"]=ci[0,a0];stats[k+"_hi"]=ci[1,a0]
                            stats[k+"_positive_years"]=(yearmeans[:,a0]>0).sum()
                            stats[k+"_omit_year_min"]=min((z[a0] for z in drop),default=np.nan)
                        rows.append(stats)
        print("block",span,len(rows),flush=True)
    save(pd.DataFrame(rows),"blocks")
    save(pd.DataFrame(per_year),"yearly")


def correction(q):
    # Same sign vector for all horizons, states and both absolute and relative tests.
    rows=[]
    for span in ("early","full","late","old"):
        groups=[];tags=[]
        for h in HORIZONS:
            t=q.times(span,h)
            years=q.years[t]
            z=raw(q,t,h,q.ids(q.keys[1:]))[:,:,:3]
            y=np.stack([np.nansum(z[years==yr],axis=0) for yr in np.unique(years)])
            groups.append(y.reshape(len(y),-1))
            tags.extend([(h,key,what) for key in q.keys[1:] for what in ("net","alpha","style")])
        v=np.concatenate(groups,axis=1)
        p,adj=rademacher(v)
        for j,(h,key,what) in enumerate(tags):
            rows.append(dict(period=span,h=h,key=key,metric=what,years=len(v),tests=v.shape[1],
                             p=p[j],adjusted=adj[j],positive=v[:,j].sum()>0))
        print("joint",span,v.shape,flush=True)
    save(pd.DataFrame(rows),"sign_flip")


def main():
    q=Matrix(revised=True)
    correction(q)
    blocks(q,locked())


if __name__=="__main__":main()
