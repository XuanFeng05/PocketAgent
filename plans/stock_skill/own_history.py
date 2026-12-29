"""Compare a stock's score with its own previous observations. Never use later dates for decisions."""
from alert_review import *
ABLATION="Self"


def prior_pct(a,window=250,minimum=120):
    """Percent strictly lower, with half credit for ties. Current observation excluded."""
    m=pd.DataFrame(a).rolling(window+1,min_periods=minimum+1)
    rank=m.rank(method="average").to_numpy()
    n=m.count().to_numpy()
    return safe(rank-1,n-1)


def matrix(q):
    lo,hi=q.span("test");start,offs,s,ready=bounds(q)
    score=load("scores")
    dense=mm("history","<f4",(hi-lo,q.S,6));dense[:]=np.nan
    for t in range(lo,hi):
        a,b=offs[t-start:t-start+2]
        idx=np.flatnonzero(ready[a:b])+a
        dense[t-lo,s[idx],:4]=score["rank"][idx]
        dense[t-lo,s[idx],5]=score["value"][idx,2]
    for k in range(0,q.S,128):
        dense[:,k:k+128,4]=prior_pct(dense[:,k:k+128,5].copy())
    dense.flush()
    print("own scores",np.isfinite(dense[:,:,4]).sum(),flush=True)


def own(q):
    start,offset,stocks,valid=bounds(q)
    lo,hi=q.span("test")
    p=panel();H=load("history");X=load("quantiles");Y=load("scores")
    board=q.stocks.board.to_numpy()
    cols=[TAGS.index(k) for k in ("atr","liquid","ema","r5","r20")]
    cache=[];clock=np.full((2,q.S,1),-1000,int)
    for t in range(lo,hi):
        a,b=offset[t-start:t-start+2]
        idx=np.flatnonzero(valid[a:b])+a
        names=stocks[idx]
        pct=H[t-lo,names,4,None]
        enough=np.isfinite(pct[:,0])
        if not enough.any():continue
        z=X[idx][:,cols].astype("f8")/(32767*2)
        for j,side in enumerate(SIDES):
            tail,opened=hits(pct,names,t,side,clock[j]);w=np.flatnonzero(opened[:,0])
            if not len(w):continue
            row=dict(t=t,s=names[w],index0=idx[w],model=4,side=side,rank=pct[w,0],
              score=H[t-lo,names[w],5],cross=Y["rank"][idx[w],2])
            for h in HORIZONS:
                if t+h>=hi:continue
                fill,ok,raw,quoted,free=marks(p,t,names,h,side)
                # Like the original alerts, use the entire same-date scored market.
                row[f"r{h}"]=raw[w];row[f"m{h}"]=np.nanmean(raw)
                if h==20:
                    row.update(fill=fill[w],quoted=quoted[w],exitable=free[w])
                    near=np.full(len(w),np.nan);dist=near.copy()
                    take=ok[w]
                    near[take],dist[take]=nearest(z,board[names],raw,w[take],tail[:,0]|~enough)
                    row.update(near=near,distance=dist)
            cache.append(pd.DataFrame(row))
    d=pd.concat(cache,ignore_index=True)
    for f in ["fill","quoted","exitable"]:d[f]=d[f].eq(True)
    d.to_parquet(OUT/"own.parquet",index=False)
    print("self",len(d),flush=True)
    evaluate(q,"own")


if __name__=="__main__":
    q=Study()
    if "--reuse" not in sys.argv:matrix(q)
    own(q)
