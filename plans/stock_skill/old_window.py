"""Pre-2019 historical robustness, using expanding data starting in 2011 on the earlier clock."""
from accounts import *
from delta import pct


class Historical:
    def __init__(self,q,start,stop):
        self.q=q;self.segments=[int(np.flatnonzero(q.years==yr)[0]) for yr in (start,stop)]
    def span(self,p):
        if p=="test":return self.segments
        return self.q.span(p)
    def __getattr__(self,k):return getattr(self.q,k)


def train(q):
    p=panel();start,offset,s,ready=bounds(q);rank=load("quantiles")
    # Recompute 2019 from scratch and compare the shared cutoff before using the earlier fits.
    beta=fit(q,p,start,offset,s,ready,rank,range(2014,2020),"past_windows")
    np.testing.assert_allclose(beta[-1,:,:3],load("coeff")[0,:,:3],atol=1.e-10,rtol=1.e-9)
    np.save(OUT/"past_coeff.npy",beta)
    a,b=q.span("test")
    pred=mm("past_scores","<f4",(b-a,q.S,6));pred[:]=np.nan
    other=mm("past_ema","<f4",(b-a,q.S,3));other[:]=np.nan
    for t in range(a,b):
        i,j=offset[t-start:t-start+2]
        where=np.flatnonzero(ready[i:j])+i
        z=centered(rank[where])@beta[q.years[t]-2014]
        for k in range(3):pred[t-a,s[where],k]=pct(z[:,k])
        pred[t-a,s[where],5]=z[:,2]
        other[t-a,s[where],2]=pct(-p["bias"][t,s[where]])
    pred.flush();other.flush()


def historical(q):
    rules=[r for r in RULES if r.label in ("hold","C_buy","C_early","b80","panic","C_avoid","C_protect","EMA_avoid")]
    h=load("past_scores");e=load("past_ema")
    df=run(q,rules,name="past",archive=(h,e))
    result=read("past_years")
    print(result.pivot(index="year",columns="rule",values="mean").round(4).to_string())
    # Pattern replication on individual signals, no annual resetting of cooldown.
    p=panel();board=q.stocks.board.to_numpy();start,offset,stock,ready=bounds(q)
    a,b=q.span("test");last=np.full((2,q.S,1),-999,int)
    rank=load("quantiles");m=[TAGS.index(k) for k in ("atr","liquid","ema","r5","r20")]
    events=[]
    for t in range(a,b-20):
        left,right=offset[t-start:t-start+2]
        ix=np.flatnonzero(ready[left:right])+left
        s=stock[ix];x=rank[ix][:,m].astype("f8")/(2*32767)
        for j,side in enumerate(SIDES):
            tail,fresh=hits(h[t-a,s,2,None],s,t,side,last[j]);ii=np.flatnonzero(fresh)
            if not len(ii):continue
            fill,known,y,quoted,exit_ok=marks(p,t,s,20,side)
            z=ii[known[ii]]
            if not len(z):continue
            ref,dist=nearest(x,board[s],y,z,tail[:,0])
            g=y[z];net=profit(side,1+g)
            events.append(dict(t=t,year=q.years[t],side=side,n=len(z),ret=g.mean(),win=(net>0).mean(),net=net.mean(),
                 market=side*(g.mean()-np.nanmean(y)),peer=side*np.nanmean(g-ref)))
    out=pd.DataFrame(events);save(out,"past_alerts")
    save(out.groupby(["year","side"]).agg(n=("n","sum"),ret=("ret","mean"),net=("net","mean"),win=("win","mean"),
              market=("market","mean"),peer=("peer","mean")).reset_index(),"past_signals")
    print(out.groupby("side")[["net","market","peer"]].mean().round(5))


if __name__=="__main__":
    q=Historical(Study(),2014,2019)
    if "--reuse" not in sys.argv:train(q)
    historical(q)
