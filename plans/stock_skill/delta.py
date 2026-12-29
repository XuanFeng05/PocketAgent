"""Decompose stable stock characteristics from changes, with labels released only after maturity."""
from alert_review import *
from collections import deque


def powers(z):
    v=z.astype("f8")/32767
    return np.column_stack([v,v*v])


def pct(v):
    return (pd.Series(v).rank(method="average").to_numpy()-.5)/len(v)


class Deviations:
    def __init__(self,n,d):
        self.total=np.zeros((n,d),float)
        self.count=np.zeros(n,int)
    def add(self,s,z,sign):
        self.total[s]+=sign*z
        self.count[s]+=sign
    def get(self,s,z,minimum=120):
        allowed=self.count[s]>=minimum
        return allowed,z[allowed]-self.total[s[allowed]]/self.count[s[allowed],None]


def model(q):
    p=panel();lo,hi=q.span("test");start,offset,s,ready=bounds(q)
    ranks=load("quantiles");delta=mm("delta","<f4",(hi-lo,q.S,3));delta[:]=np.nan
    dim=2*len(TAGS)
    history=Deviations(q.S,dim);xx=np.zeros((dim,dim));xy=np.zeros(dim)
    pending=deque();dates=0;points=0;logs=[];coef=[];year=-1;timer=time.monotonic()
    def ids_at(t):
        a,b=offset[t-start:t-start+2]
        return np.flatnonzero(ready[a:b])+a
    last=None;first=None
    for t in range(start,q.T):
        while pending and pending[0][0]+20<t:
            last,a,b,n=pending.popleft()
            if first is None:first=last
            xx+=a;xy+=b;dates+=1;points+=n
        if t>=lo and year!=q.years[t]:
            year=q.years[t];assert last+20<t
            beta=np.linalg.solve(xx/dates+np.eye(dim)*PENALTY,xy/dates)
            logs.append(dict(year=year,first=q.days[first],last_signal=q.days[last],last_label=q.days[last+20],
                   first_test=q.days[t],stocks_days=points,dates=dates))
            coef.append(beta)
            print("Delta",year,dates,points,round(time.monotonic()-timer,1),flush=True)
        idx=ids_at(t);names=s[idx];raw=powers(ranks[idx])
        use,x=history.get(names,raw)
        current=names[use]
        if len(x)>0:
            x-=x.mean(0)
        if t>=lo:
            prediction=x@beta
            delta[t-lo,current,0]=pct(prediction)
            delta[t-lo,current,1]=prediction
            # Simple price-only contrarian control on the same stock eligibility as C.
            delta[t-lo,names,2]=pct(-p["bias"][t,names])
        if len(x)>=50 and t+20<hi and q.years[t]<q.years[hi-1]:
            ok,y=labels(p,t,current)
            if ok.sum()>=50:
                train=x[ok];train-=train.mean(0)
                y=y[ok];y-=y.mean()
                pending.append((t,train.T@train/len(y),train.T@y/len(y),len(y)))
        history.add(names,raw,1)
        if t-start>=250:
            old=ids_at(t-250)
            history.add(s[old],powers(ranks[old]),-1)
    delta.flush();save(pd.DataFrame(logs),"delta_windows")
    np.save(OUT/"delta_coeff.npy",coef)
    print("scored",np.isfinite(delta[:,:,0]).sum(),flush=True)


def additional(q):
    lo,hi=q.span("test")
    start,offset,s,valid=bounds(q);p=panel()
    forecast=load("delta");board=q.stocks.board.to_numpy()
    ranks=load("quantiles");f=[TAGS.index(k) for k in ("atr","liquid","ema","r5","r20")]
    clocks=np.full((2,q.S,2),-1000,int);cache=[];chunks=[]
    for t in range(lo,hi):
        a,b=offset[t-start:t-start+2];idx=np.flatnonzero(valid[a:b])+a
        names=s[idx];v=forecast[t-lo,names]
        rank=v[:,[0,2]];score=np.column_stack([v[:,1],-p["bias"][t,names]])
        X=ranks[idx][:,f].astype("f8")/(2*32767)
        for j,side in enumerate(SIDES):
            tail,entered=hits(rank,names,t,side,clocks[j]);w,k=np.where(entered)
            if not len(w):continue
            le=dict(s=names[w],t=t,index0=idx[w],model=k+5,side=side,score=score[w,k],rank=rank[w,k])
            for h in HORIZONS:
                if t+h>=hi:continue
                filled,ok,y,quoted,free=marks(p,t,names,h,side)
                le[f"r{h}"]=y[w];le[f"m{h}"]=np.nanmean(y)
                if h==20:
                    near=np.full(len(w),np.nan);space=near.copy()
                    for m in range(2):
                        loc=(k==m)&ok[w]
                        near[loc],space[loc]=nearest(X,board[names],y,w[loc],tail[:,m]|~np.isfinite(rank[:,m]))
                    le.update(fill=filled[w],quoted=quoted[w],exitable=free[w],near=near,distance=space)
            cache.append(pd.DataFrame(le))
        if len(cache)>200:
            chunks.append(pd.concat(cache,ignore_index=True));cache=[]
    d=pd.concat([*chunks,*cache],ignore_index=True)
    for field in ["fill","quoted","exitable"]:d[field]=d[field].eq(True)
    d.to_parquet(OUT/"extra.parquet",index=False)
    evaluate(q,"extra")


if __name__=="__main__":
    q=Study()
    if "--reuse" not in sys.argv:model(q)
    additional(q)
