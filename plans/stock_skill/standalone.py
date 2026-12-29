"""Independent stock signals. Evaluation stops at the last fully marked window."""
from skill_model import *


def marks(P,t,names,h,side):
    entry=t+1;end=t+h
    valid=(P["flag"][entry,names]&(BUY if side>0 else SELL))!=0
    ok=valid&(P["barrier"][end,names]==P["barrier"][t,names])
    raw=np.full(len(names),np.nan)
    raw[ok]=P["close"][end,names[ok]]/P["open"][entry,names[ok]]-1.
    end_free=(P["flag"][end,names]&(SELL_C if side==1 else BUY_C))!=0
    quoted=(P["flag"][end,names]&VALID)>0
    return valid,ok,raw,quoted,end_free


def hits(ranks,stocks,t,side,last):
    zone=ranks>=.9 if side==1 else ranks<=.1
    opened=zone&(t-last[stocks]>=20)
    a,b=np.where(opened)
    last[stocks[a],b]=t
    return zone,opened


def nearest(rank,board,raw,where,forbidden,k=15):
    """Counterfactual peers outside the same tail. Ranks known on the decision date."""
    benchmarks=np.full(len(where),np.nan);spaces=benchmarks.copy()
    for b in np.unique(board[where]):
        loc=np.flatnonzero(board[where]==b)
        peers=np.flatnonzero((board==b)&~forbidden&np.isfinite(raw))
        if len(peers)<k:continue
        keys=rank[peers]
        for n in range(0,len(loc),70):
            part=loc[n:n+70]
            q=rank[where[part]]
            distance=((q*q).sum(1)[:,None]+(keys*keys).sum(1)[None,:]-2*(q@keys.T)).clip(min=0.)
            choices=np.argpartition(distance,k-1,axis=1)[:,:k]
            benchmarks[part]=raw[peers[choices]].mean(axis=1)
            spaces[part]=np.sqrt(np.take_along_axis(distance,choices,axis=1)/rank.shape[1]).mean(1)
    return benchmarks,spaces


def build():
    q=Study();P=panel()
    start,offset,stocks,valid=bounds(q)
    ranks=load("quantiles");scores=load("scores");board=q.stocks.board.to_numpy()
    columns=[TAGS.index(k) for k in ("atr","liquid","ema","r5","r20")]
    lo,hi=q.span("test")
    blocks=[];data=[];cache=[]
    timer=time.monotonic()
    clock=np.full((2,q.S,len(MODELS)),-1000,dtype=int)
    for t in range(lo,hi):
        left,right=offset[t-start:t-start+2]
        ids=np.flatnonzero(valid[left:right])+left
        if not len(ids):continue
        s=stocks[ids]
        rank=scores["rank"][ids];Z=ranks[ids][:,columns].astype("f8")/(32767*2)
        tags=board[s]
        percent=scores["value"][ids]
        for j,side in enumerate(SIDES):
            tail,opened=hits(rank,s,t,side,clock[j])
            order,model=np.where(opened)
            if not len(order):continue
            out=dict(t=np.full(len(order),t),s=s[order],index0=ids[order],
               model=model,side=np.full(len(order),side),score=percent[order,model],rank=rank[order,model])
            for h in HORIZONS:
                if t+h>=hi:continue
                fill,ok,y,quote,free=marks(P,t,s,h,side)
                mean=np.nanmean(y)
                out[f"r{h}"]=y[order];out[f"m{h}"]=np.full(len(order),mean)
                if h==20:
                    out.update(fill=fill[order],quoted=quote[order],exitable=free[order])
                    near=np.full(len(order),np.nan);space=near.copy()
                    for k in range(len(MODELS)):
                        take=(model==k)&ok[order]
                        near[take],space[take]=nearest(Z,tags,y,order[take],tail[:,k])
                    out.update(near=near,distance=space)
                    cache.append((t,side,len(ids),int(ok.sum()),mean))
            data.append(out)
        if len(data)>=125:
            blocks.append(pd.concat([pd.DataFrame(x) for x in data],ignore_index=True))
            data=[]
        if (t-lo)%200==0:print("dates",t-lo,round(time.monotonic()-timer,1),flush=True)
    if data:blocks.append(pd.concat([pd.DataFrame(x) for x in data],ignore_index=True))
    d=pd.concat(blocks,ignore_index=True)
    for field in ["t","s","model","side","index0"]:d[field]=d[field].astype("i4")
    for field in ["fill","quoted","exitable"]:d[field]=d[field].eq(True)
    assert not d.duplicated(["t","s","model","side"]).any()
    d.to_parquet(OUT/"signals.parquet",index=False)
    save(pd.DataFrame(cache,columns=["t","side","n","filled","avg"]),"universe")
    print("alerts",len(d),flush=True)


if __name__=="__main__":build()
