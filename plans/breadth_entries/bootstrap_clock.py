"""Moving-block sensitivity. Re-clock each resampled joint history before scoring.

All stock observations and controls from a day travel together. No artificial return is
computed across a resampling seam. Use the selected day's original forward labels.
"""
from session_limits import guard
from panels import load
from market import market
from engine import Market,dates,np,pd,OUT,HORIZONS
import sys,time


def sequence(a,n):
    return np.convolve(a.astype(int),np.ones(n,dtype=int),mode="full")[:len(a)]==n


def gates(f):
    b=f.b.to_numpy()
    a=f.a.to_numpy()
    base=(b>=.2)&(a>=.1)
    keys={"dual":base,"b20":b>=.20,"a10":a>=.10,"rsi":f.r.to_numpy()>=.20,
          "s25":base&(f.strength.to_numpy()>=.25)}
    for i in (2,3,4,5,6):
        keys[f"run{i}"]=sequence(base,i)
    for d in (.15,.175,.2,.225,.25):
        for z in (.05,.075,.10,.125,.15):
            if (d,z)==(.2,.1):continue
            keys[f"b{d*100:g}_a{z*100:g}"]=(b>=d)&(a>=z)
    return keys


def clock_sum(idx,active,score,h):
    """Gather first admissible date and jump h positions; vectorize over histories."""
    k,n=idx.shape
    hit=active[idx]
    nxt=np.where(hit,np.arange(n,dtype="i4"),np.int32(n))
    nxt[:]=np.minimum.accumulate(nxt[:,::-1],axis=1)[:,::-1]
    pos=nxt[:,0].copy()
    total=np.zeros((k,score.shape[1]),float)
    count=np.zeros(k,dtype="i4")
    while True:
        alive=np.flatnonzero(pos<n)
        if len(alive)==0:break
        day=idx[alive,pos[alive]]
        total[alive]+=score[day]
        count[alive]+=1
        pos[alive]+=h
        keep=alive[pos[alive]<n]
        pos[keep]=nxt[keep,pos[keep]]
    return count, np.divide(total,count[:,None],where=count[:,None]>0,out=np.full_like(total,np.nan))


def make(m,period,h):
    q=load(h,period=="old")
    lo,hi=dates(m,period)
    ix=np.arange(lo,hi-h)
    q=q[(q.t>=lo)&(q.t<hi-h)]
    a=q[q.group=="discount_q"].set_index("t").reindex(ix)
    def val(g):
        return q[q.group==g].set_index("t").carry.reindex(ix).to_numpy()
    y=a.carry.to_numpy()
    pay=val("market")
    score={"ret":y,"edge":y-pay,"pool":y-val("normal"),"hit":(y>0).astype(float),
           "beat":(y>pay).astype(float),"bad":(y<-.1).astype(float),
           "clipped":np.clip(y,-.2,.2),"worst_bound":a.writeoff.to_numpy(),
           "drop":y-val("discount_bottom"),"vs20":y-val("discount_20"),
           "vs_strength":y-val("strength_20"),"vs_atr":y-val("norm_q"),
           "vs_dip":y-val("dip"),"vs_dry":y-val("dry"),"vs_week":y-val("trend_up")}
    scores=np.column_stack(list(score.values()))
    label=list(score)
    masks={k:v[ix] for k,v in gates(market(m)).items()}
    used=np.logical_or.reduce(list(masks.values()))
    assert np.isfinite(scores[used]).all()
    return scores,label,masks


def replicate(scores,keys,masks,h,size,draws,seed):
    """Same sampled calendar for every competing clock. The event counts can differ."""
    n=len(scores)
    blocks=(n+size-1)//size
    rng=np.random.default_rng(seed)
    results={k:[] for k in masks}
    tic=time.monotonic()
    for first in range(0,draws,512):
        guard()
        k=min(draws-first,512)
        starts=rng.integers(0,n,size=(k,blocks),dtype="i4")
        idx=((starts[:,:,None]+np.arange(size,dtype="i4"))%n).reshape(k,-1)[:,:n]
        for key,mask in masks.items():
            count,out=clock_sum(idx,mask,scores,h)
            results[key].append(np.column_stack([count,out]))
    print("draws",draws,"length",size,"gates",len(masks),"seconds",round(time.monotonic()-tic,1),flush=True)
    return {k:np.vstack(data) for k,data in results.items()}


def compute(period,h,size,draws,scores,keys,masks):
    z=replicate(scores,keys,masks,h,size,draws,20261227+size*100+h)
    n=len(scores)
    obs={}
    for name,gate in masks.items():
        count,result=clock_sum(np.arange(n)[None,:],gate,scores,h)
        obs[name]=np.r_[count,result[0]]
    labels=["windows"]+keys
    out=[]
    def add(name,metric,observed,arr):
        arr=arr[np.isfinite(arr)]
        if not len(arr):return
        lo,med,hi=np.quantile(arr,[.025,.5,.975])
        out.append(dict(period=period,h=h,size=size,gate=name,metric=metric,draws=draws,valid=len(arr),
            observed=observed,mean=arr.mean(),median=med,lo=lo,hi=hi,positive=(arr>0).mean()))
    for name,val in z.items():
        for k,metric in enumerate(labels):
            add(name,metric,obs[name][k],val[:,k])
        if name!="dual":
            for k in [1,2]:
                add(name,"vs_dual_"+labels[k],obs[name][k]-obs["dual"][k],val[:,k]-z["dual"][:,k])
    # Report the neighborhood of definitions rather than optimizing on the sample.
    nearby=["dual"]+[k for k in z if "_a" in k]
    if len(nearby)>1:
        for k in [1,2,3]:
            a=np.column_stack([z[n][:,k] for n in nearby])
            v=np.array([obs[n][k] for n in nearby])
            add("neighbors_min",labels[k],v.min(),np.nanmin(a,axis=1))
            add("neighbors_median",labels[k],np.median(v),np.nanmedian(a,axis=1))
    return pd.DataFrame(out)


def main():
    folder=OUT/"bootstrap_clock"
    folder.mkdir(exist_ok=True)
    tables=[]
    for h in [20,5,10,60]:
        for period in ["full","old"]:
            scores,keys,all_gates=make(Market(),period,h)
            for size in ([120,60,240,480,720] if h==20 else [120,240]):
                file=folder/f"{period}-{h}-{size}.parquet"
                if "--resume" in sys.argv and file.is_file():
                    tables.append(pd.read_parquet(file))
                    continue
                masks=all_gates if h==20 else {k:v for k,v in all_gates.items() if "_a" not in k}
                draws=20000 if size==120 else 10000
                print(period,h,size,flush=True)
                result=compute(period,h,size,draws,scores,keys,masks)
                result.to_parquet(file,index=False)
                tables.append(result)
            load.cache_clear()
    pd.concat(tables,ignore_index=True).to_csv(OUT/"clock_intervals.csv",index=False)


if __name__=="__main__":main()
