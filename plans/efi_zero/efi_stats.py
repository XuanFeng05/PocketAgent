"""Inference uses dates as the unit. Keep gaps in the exchange calendar."""
import math
from efi_data import np,pd,H


def hac(y,lag):
    """OLS on a constant over paired dates, Newey-West scores on the full market clock."""
    y=np.asarray(y,dtype=float)
    ok=np.isfinite(y)
    n=int(ok.sum())
    if n<2:return dict(days=n,diff=np.nan,se=np.nan,lo=np.nan,hi=np.nan,p=np.nan)
    x=float(y[ok].mean())
    e=np.where(ok,y-x,0.)
    lr=float(e@e)
    for k in range(1,min(lag+1,len(e))):
        lr+=2.*(1.-k/(lag+1.))*float(e[:-k]@e[k:])
    se=math.sqrt(max(0.,lr)/(n*(n-1)))
    p=math.erfc(abs(x/se)/math.sqrt(2)) if se else float(x==0.)
    return dict(days=n,diff=x,se=se,lo=x-1.95996398454*se,hi=x+1.95996398454*se,p=p)


def holm(p):
    p=np.asarray(p,float)
    if not np.isfinite(p).all():raise ValueError("Missing test in declared family")
    order=np.argsort(p,kind="stable")
    adjusted=np.empty_like(p)
    adjusted[order]=np.minimum(1.,np.maximum.accumulate(p[order]*np.arange(len(p),0,-1)))
    return adjusted


def blocks(y,size=120,reps=5000,seed=617341):
    """Moving block bootstrap. Draw contiguous blocks of calendar dates together."""
    y=np.asarray(y,float);ok=np.isfinite(y)
    r=np.r_[0.,np.cumsum(np.where(ok,y,0.))];n=np.r_[0,np.cumsum(ok)]
    length=len(y)
    size=min(size,length)
    rng=np.random.default_rng(seed)
    m=int(np.ceil(length/size))
    starts=rng.integers(0,length-size+1,size=(reps,m))
    ends=starts+size
    ends[:,-1]-=m*size-length
    values=(r[ends]-r[starts]).sum(axis=1)
    counts=(n[ends]-n[starts]).sum(axis=1)
    if not np.any(counts>0):return dict(block_lo=np.nan,block_hi=np.nan)
    a,b=np.quantile(values[counts>0]/counts[counts>0],[.025,.975])
    return dict(block_lo=float(a),block_hi=float(b))


def safe(a,n):
    return np.divide(a,n,out=np.full_like(a,np.nan,dtype=float),where=n>0)


def contrast(a,b,col,h,bootstrap=False):
    both=(a[:,0]>0)&(b[:,0]>0)
    spread=safe(a[:,col],a[:,0])-safe(b[:,col],b[:,0])
    spread[~both]=np.nan
    effect=hac(spread,max(20,2*h))
    effect.update(left_n=int(a[both,0].sum()),right_n=int(b[both,0].sum()),
             left=safe(a[both,col],a[both,0]).mean() if both.any() else np.nan,
             right=safe(b[both,col],b[both,0]).mean() if both.any() else np.nan)
    if bootstrap:effect.update(blocks(spread))
    return effect,spread


def descriptive(x):
    daily=safe(x[:,1:],x[:,0,None]);n=int(x[:,0].sum());live=x[:,0]>0
    if not n:return {"n":0,"dates":0}
    labels=("ret","win","net","win_net","blocked")
    a=x[live,1:].sum(0)/n
    b=daily[live].mean(0)
    return dict(n=n,dates=int(live.sum()),**dict(zip(labels,a)),**{"date_"+k:v for k,v in zip(labels,b)})
