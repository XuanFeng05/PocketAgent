"""Within each event, sample N names without replacement. Price paths include rejected orders as cash.

Conditional spread of outcomes over possible watchlists, not independent market samples.
Disk checkpoints make each journal resumable. The single-name case is exact in each window.
"""
from archive import np,pd,Market,OUT
from market import anchors,market
from risk import horizon
from engine import dates
from dense import picks
from session_limits import guard
import sys
import time

SIZES=(1,3,5,10,20,50)
DRAWS=50000
BLOCK=768
SEED=27122026


def draw(rng,n,k,b):
    """Uniform ordered draw. Use random permutation for dense samples, retry collisions otherwise."""
    if n<=k*3:
        return rng.random((b,n)).argsort(1)[:,:k]
    a=rng.integers(n,size=(b,k),dtype=np.int32)
    for i in range(1,k):
        bad=np.flatnonzero((a[:,i:i+1]==a[:,:i]).any(axis=1))
        while len(bad):
            a[bad,i]=rng.integers(n,size=len(bad))
            bad=bad[(a[bad,i:i+1]==a[bad,:i]).any(axis=1)]
    return a


def values(v):
    peak=np.maximum(0,np.maximum.accumulate(v,axis=1))
    mdd=((peak-v)/(1+peak)).max(1)
    return np.column_stack((v[:,-1],mdd))


def stats(p):
    x=p[:,0]
    dd=p[:,1]
    return dict(mean=x.mean(),win=(x>0).mean(),loss10=(x<-.1).mean(),loss20=(x<-.2).mean(),
        q01=np.quantile(x,.01),q05=np.quantile(x,.05),q25=np.quantile(x,.25),
        median=np.median(x),q75=np.quantile(x,.75),q95=np.quantile(x,.95),
        dd15=(dd>.15).mean(),dd20=(dd>.20).mean(),avgdd=dd.mean(),q95dd=np.quantile(dd,.95))


def simulate(curve,rng,draws=DRAWS):
    n,h=curve.shape
    assert n and np.isfinite(curve).all()
    base=values(curve)
    sizes=sorted(set(k for k in SIZES if 1<k<n))
    paths={k:np.empty((draws,2)) for k in sizes}
    if sizes:
        for j in range(0,draws,BLOCK):
            guard()
            nb=min(BLOCK,draws-j)
            indices=draw(rng,n,sizes[-1],nb)
            sums=np.cumsum(curve[indices],axis=1)
            for k in sizes:
                paths[k][j:j+nb]=values(sums[:,k-1,:]/k)
    allnames=values(curve.mean(0,keepdims=True))
    for k in SIZES+(0,):
        actual=min(k,n) if k else n
        z=allnames if actual==n else base if actual==1 else paths[k]
        # Exact first moment. Compare simulation to known mean and retain simulated error.
        err=z[:,0].mean()-allnames[0,0]
        scale=np.std(z[:,0])/np.sqrt(len(z))
        assert abs(err)<6*scale+1e-8
        yield dict(k=k,count=actual,total=n,draws=len(z),error=err,**stats(z))


def main():
    m=Market()
    f=market(m)
    folder=OUT/"sampling"
    folder.mkdir(exist_ok=True)
    aux="--aux" in sys.argv
    horizons=(5,10,60) if aux else (20,)
    tables=[]
    for h in horizons:
        for period in ("full","old","recent"):
            ts=anchors(f,*dates(m,period),h,0,"dual")
            tic=time.monotonic()
            for i,t in enumerate(ts):
                guard()
                part=folder/f"{t}_{h}.csv"
                if part.exists() and "--resume" in sys.argv:
                    table=pd.read_csv(part)
                else:
                    choices=picks(m,t)
                    curve,_,_=horizon(m,t,h)
                    rows=[]
                    for j,group in enumerate(("discount_q","normal","market")):
                        seed=np.random.default_rng([SEED,h,t,j])
                        z=choices[group]
                        if not z.any():continue
                        for r in simulate(curve[:,z].T,seed):
                            rows.append(dict(t=t,date=m.days[t],h=h,group=group,**r))
                    table=pd.DataFrame(rows)
                    table.to_csv(part,index=False)
                tables.append(table.assign(period=period))
                if i%5==0 or i==len(ts)-1:
                    print(period,h,i+1,len(ts),round(time.monotonic()-tic,2),flush=True)
    d=pd.concat(tables,ignore_index=True)
    tag="aux_" if aux else ""
    d.to_csv(OUT/(tag+"dispersion_events.csv"),index=False)
    groups=d.groupby(["period","h","group","k"])
    out=groups.mean(numeric_only=True)
    out["events"]=groups.size()
    out["min_count"]=groups["count"].min()
    out["max_error"]=groups.error.apply(lambda x:x.abs().max())
    out.reset_index().to_csv(OUT/(tag+"dispersion.csv"),index=False)


if __name__=="__main__":main()
