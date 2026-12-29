"""Annual expanding cross-sectional ridge. Outcome fitting and prediction use disjoint clocks."""
from skills_data import *
PENALTY=.02
SCORE=np.dtype([("value","<f4",4),("rank","<f4",4)])
def bounds(q):
    return q.span("full")[0],load("offsets"),load("stocks"),load("ready")


def centered(x):
    # Float32 storage is sufficient for ranks. Fit and forecast in double precision.
    u=x.astype("f8")/32767.
    z=np.concatenate([u,u**2],axis=1)
    return z-z.mean(axis=0,keepdims=True)


def rank_input(q):
    start,offset,stocks,valid=bounds(q)
    raw=load("features")
    ranked=mm("quantiles","<i2",raw.shape)
    timer=time.monotonic();missing=np.zeros(len(TAGS),int)
    for k in range(q.T-start):
        a,b=offset[k:k+2];where=np.flatnonzero(valid[a:b])+a
        if len(where)<2:continue
        v=raw[where]
        missing+=np.sum(~np.isfinite(v),axis=0)
        z=pd.DataFrame(v).rank(method="average",axis=0).to_numpy()
        # Mapping gives exact zero for the middle value, including a constant column.
        n=np.isfinite(v).sum(axis=0)
        scaled=(2*z-n-1)/np.maximum(n,1)
        ranked[where]=np.rint(np.nan_to_num(scaled)*32767.).astype("i2")
        if k%600==0:print("ranks",k,round(time.monotonic()-timer,1),flush=True)
    ranked.flush()
    save(pd.DataFrame(dict(name=TAGS,nonfinite=missing)),"missing")


def labels(P,t,s,h=20):
    end=t+h
    ok=((P["flag"][t+1,s]&VALID)>0)&(P["barrier"][t,s]==P["barrier"][end,s])
    change=np.divide(P["close"][end,s],P["open"][t+1,s],where=ok,out=np.ones(len(s)))-1.
    return ok,np.clip(change,-.30,.30)


def fit(q,P,start,offs,stocks,ready,ranked,years=range(2019,2027),window_file="windows"):
    d=2*len(TAGS);x2=np.zeros((d,d));xy=np.zeros(d);terms=np.arange(d)
    family=np.arange(d)%len(TAGS)
    blocks=[terms[family<len(A)],terms[family>=len(A)],terms]
    history=[];weights=[];count=0;n=0;cursor=start
    for year in years:
        switch=int(np.flatnonzero(q.years==year)[0])
        for t in range(cursor,switch-20):
            idx=offs[t-start:t-start+2]
            at=np.flatnonzero(ready[idx[0]:idx[1]])+idx[0]
            if len(at)<50:continue
            valid,y=labels(P,t,stocks[at])
            if valid.sum()<50:continue
            x=centered(ranked[at])[valid]
            x-=x.mean(axis=0)
            y=y[valid];y-=y.mean()
            x2+=x.T@x/len(y);xy+=x.T@y/len(y)
            n+=len(y);count+=1
        cursor=switch-20
        Bmat=np.zeros((d,4))
        for i,b in enumerate(blocks):
            Bmat[b,i]=np.linalg.solve(x2[np.ix_(b,b)]/count+np.eye(len(b))*PENALTY,xy[b]/count)
        Bmat[:,3]=Bmat[:,2] if not weights else weights[0][:,2]
        weights.append(Bmat)
        history.append(dict(year=year,first=q.days[start],last_signal=q.days[cursor-1],
          last_label=q.days[cursor-1+20],first_test=q.days[switch],stocks_days=n,dates=count))
        print("trained",year,count,n,flush=True)
    save(pd.DataFrame(history),window_file)
    return np.stack(weights)


def score(q,coeff):
    start,offs,stocks,ready=bounds(q)
    ranks=load("quantiles")
    y=mm("scores",SCORE,(len(stocks),))
    y["value"]=np.nan;y["rank"]=np.nan
    rows=[]
    for t in range(q.span("test")[0],q.T):
        left,right=offs[t-start:t-start+2]
        at=np.flatnonzero(ready[left:right])+left
        b=coeff[q.years[t]-2019]
        hat=centered(ranks[at])@b
        r=pd.DataFrame(hat).rank(method="average",axis=0).to_numpy()
        z=(r-.5)/len(r)
        y["value"][at]=hat;y["rank"][at]=z
        rows.append(dict(t=t,date=q.days[t],covered=len(at),eligible=int(right-left)))
    y.flush()
    save(pd.DataFrame(rows),"coverage")
    coef=[]
    for j,matrix in enumerate(coeff):
        for w,model in enumerate(MODELS):
            for k,name in enumerate(TAGS):
                coef.append(dict(year=2019+j,model=model,variable=name,label=GLOSS[k],linear=matrix[k,w],
                     square=matrix[k+len(TAGS),w]))
    save(pd.DataFrame(coef),"coefficients")
    print("scored",sum(r["covered"] for r in rows),flush=True)


if __name__=="__main__":
    q=Study()
    if "--reuse-ranks" not in sys.argv:rank_input(q)
    m=fit(q,panel(),*bounds(q),load("quantiles"))
    np.save(OUT/"coeff.npy",m)
    score(q,m)
