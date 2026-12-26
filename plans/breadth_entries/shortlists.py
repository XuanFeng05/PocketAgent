"""Small-list robustness conditional on the frozen entry screen, all equally weighted.

Signal-side ranking functions never see the forward path. Bootstrap sample indices are
shared across names, preserving contemporaneous co-movement.
"""
from archive import np,pd,OUT,bit,HORIZONS
from engine import Study,dates
from market import anchors
from dense import picks
from risk import horizon,drawdown
from session_limits import guard
from pathlib import Path
import sys,time

K=(1,5,10,20)
RESAMPLES=2000
STORE=OUT/"shortlists"


def features(m,f,t,ids,n):
    # The first day of the broad decline may be unusual. Exclude the trigger close.
    a=max(0,t-n)
    data=m.bar[a:t,ids]
    x=np.where(data["valid"]>0,np.clip(data["move"],-.2,.2),np.nan).T.astype(float)
    market=f.ret.to_numpy()[a:t]
    ok=np.isfinite(x)
    center=np.nansum(x,axis=1)/np.maximum(ok.sum(1),1)
    # Impute only to form technical estimates, never to construct outcome labels.
    return np.where(ok,x,center[:,None]),market,ok.mean(1)>=.80 if x.shape[1] else np.zeros(len(ids),bool)


def path_ranks(x,y,eligible,seed,need):
    """Volatility, market sensitivity and greedy min-max correlation at each bootstrap."""
    # x = b by names by days; y = b by 1 by days
    x=x-x.mean(-1,keepdims=True)
    y=y-y.mean(-1,keepdims=True)
    norm=np.sqrt(np.einsum("bnd,bnd->bn",x,x))
    valid=eligible[None,:]&(norm>1e-10)
    volatility=np.where(valid,norm,np.inf)
    beta=np.where(valid,np.einsum("bnd,bd->bn",x,y[:,0,:]),np.inf)
    ranks={"volatility":np.argsort(volatility,axis=1,kind="stable")[:,:need],
           "beta":np.argsort(beta,axis=1,kind="stable")[:,:need]}
    normed=x/np.maximum(norm[:,:,None],1e-10)
    batch=np.arange(len(x))
    best=np.full(len(x),seed,dtype=np.int32)
    maxcorr=np.where(valid,-2.,2.)
    chosen=np.empty((len(x),need),dtype=np.int32)
    # Use the deepest discount as the first candidate. For the rest greedily
    # minimize the highest estimated correlation with any name already chosen.
    for j in range(need):
        chosen[:,j]=best
        if j==need-1:break
        rho=np.einsum("bnd,bd->bn",normed,normed[batch,best])
        np.maximum(maxcorr,rho,out=maxcorr)
        maxcorr[batch,best]=np.inf
        best=maxcorr.argmin(axis=1)
    ranks["correlation"]=chosen
    return ranks


def deterministic(m,f,t,ids):
    a=m.bar[t,ids]
    order=lambda val:np.argsort(val,kind="stable")
    orders=dict(deepest=order(a["d"]),shallow=order(-a["d"]),liquidity=order(-a["amt"]),
         low_atr=order(a["atr"]),high_atr=order(-a["atr"]),low_rsi=order(a["rsi"]),
         quiet=order(a["vol"]),strength=order(-(1+a["r60"])/(1+a["r5"])),
         recent_fall=order(a["r5"]),relative_atr=order(a["z"]),high_volume=order(-a["vol"]))
    for n in [60,120]:
        x,y,eligible=features(m,f,t,ids,n)
        if not len(y):continue
        ranks=path_ranks(x[None],y[None,None,:],eligible,orders["deepest"][0],min(len(ids),20))
        for name,r in ranks.items():
            orders[name+str(n)]=r[0]
    return orders


def eval_lists(curve,orders):
    n=len(curve)
    base=curve.mean(0)
    for k in K:
        count=min(k,n)
        for rule,name_list in orders.items():
            use=name_list[:count]
            assert len(use)==len(np.unique(use))==count
            if k==1 and rule.startswith("correlation"):continue
            group=curve[use]
            path=group.mean(0)
            yield dict(n=n,selected=count,k=k,method=rule,ret=path[-1],
                edge=path[-1]-base[-1],wins=(group[:,-1]>0).mean(),
                hit=int(path[-1]>0),dd=drawdown(1+path),base_dd=drawdown(1+base),
                mae=min(0,path.min()),bad15=int(drawdown(1+path)>.15))
        use=orders["deepest"][np.floor((np.arange(count)+.5)*n/count).astype(int)]
        path=curve[use].mean(0)
        yield dict(n=n,selected=count,k=k,method="spaced",ret=path[-1],edge=path[-1]-base[-1],
             wins=(curve[use,-1]>0).mean(),hit=int(path[-1]>0),dd=drawdown(1+path),
             base_dd=drawdown(1+base),mae=min(0,path.min()),bad15=int(drawdown(1+path)>.15))


def boot_one(s,t,n,ids,curve,lists,draws):
    x,y,eligible=features(s.m,s.f,t,ids,n)
    nday=len(y);size=len(ids)
    kmax=min(size,20)
    if nday<.8*n or size<5:return []
    rng=np.random.default_rng([322026,t,n])
    bins={}
    seed=lists["deepest"][0]
    base=curve.mean(0)
    for z in range(0,draws,12):
        guard()
        batch=min(draws-z,12)
        ix=((rng.integers(0,nday,size=(batch,(nday+9)//10))[:,:,None]+np.arange(10))%nday).reshape(batch,-1)[:,:nday]
        scores=path_ranks(x[:,ix].transpose(1,0,2),y[ix][:,None,:],eligible,seed,kmax)
        for name,order in scores.items():
            for k in [5,10,20]:
                if size<=k:continue
                actual=lists[name+str(n)][:k]
                mask=np.zeros(size,bool);mask[actual]=True
                chosen=order[:,:k]
                path=curve[chosen].mean(1)
                measured=np.stack([mask[chosen].mean(1),path[:,-1]-base[-1],drawdown(1+path,axis=1),
                      np.minimum(path.min(1),0.),path[:,-1]],axis=1)
                bins.setdefault((name,k),[]).append(measured)
    out=[]
    for (name,k),data in bins.items():
        a=np.vstack(data)
        assert len(a)==draws
        out.append(dict(t=t,date=s.m.days[t],days=n,k=k,method=name,pool=size,draws=draws,
             agreement=a[:,0].mean(),bound_lo=np.quantile(a[:,1],.05),bound_hi=np.quantile(a[:,1],.95),
             mean_edge=a[:,1].mean(),mean_dd=a[:,2].mean(),mean_dip=a[:,3].mean(),
             gain=(a[:,1]>0).mean(),breach=(a[:,2]>.15).mean(),ret=a[:,4].mean()))
    return out


def run():
    s=Study();m=s.m
    STORE.mkdir(exist_ok=True)
    logs=[];stats=[]
    tic=time.monotonic()
    for p in ("full","old","recent"):
        for h in (20,5,10,60):
            ts=anchors(s.f,*dates(m,p),h,0,"dual")
            for i,t in enumerate(ts):
                guard()
                ids=np.flatnonzero(picks(m,t)["discount_q"])
                if not len(ids):continue
                a,_,_=horizon(m,t,h)
                curve=a[:,ids].T
                orders=deterministic(m,s.f,t,ids)
                for row in eval_lists(curve,orders):
                    logs.append(dict(period=p,h=h,t=t,date=m.days[t],**row))
                if h!=20:continue
                for length in (60,120):
                    cache=STORE/f"{t}_{length}.parquet"
                    if "--resume" in sys.argv and cache.is_file():
                        frame=pd.read_parquet(cache)
                    else:
                        result=boot_one(s,t,length,ids,curve,orders,RESAMPLES)
                        if not result:continue
                        frame=pd.DataFrame(result)
                        frame.to_parquet(cache,index=False)
                    stats.append(frame.assign(period=p))
                if (i+1)%3==0 or i in [0,len(ts)-1]:
                    print(p,i+1,len(ts),len(ids),round(time.monotonic()-tic,1),flush=True)
    b=pd.concat(stats,ignore_index=True)
    b.to_csv(OUT/"shortlist_bootstrap.csv",index=False)
    d=pd.DataFrame(logs)
    d.to_parquet(OUT/"shortlist_windows.parquet",index=False)
    g=d.groupby(["period","h","method","k"])
    a=g.mean(numeric_only=True)
    a["events"]=g.size()
    a["enough"]=d.assign(enough=d.selected==d.k).groupby(["period","h","method","k"]).enough.sum()
    a["worst"]=g.ret.min()
    a["maxdd"]=g.dd.max()
    a["beat"]=g.edge.apply(lambda x:(x>1e-8).mean())
    a["median_edge"]=g.edge.median()
    a["exbest"]=(g.edge.sum()-g.edge.max())/(g.size()-1)
    a.reset_index().to_csv(OUT/"shortlists.csv",index=False)


if __name__=="__main__":run()
