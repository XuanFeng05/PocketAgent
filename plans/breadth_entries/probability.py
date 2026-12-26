"""Chronological reliability of historical win frequencies; don't infer per-name odds from an average."""
from archive import np,pd,HORIZONS,OUT,bit
from engine import Study,dates
from market import anchors
from dense import picks,rank
from risk import horizon,drawdown
from session_limits import guard
import json


def make_event(s,t,h):
    m=s.m
    a=m.bar[t]
    chosen=picks(m,t)["discount_q"]
    ids=np.flatnonzero(chosen)
    x=s.f.iloc[t]
    context=np.array([x.b,x.a,x.r,x.below,x.inc,x.strength,x.ret*6,x.wide])
    group=np.column_stack([m.board[ids],(a["d"][ids]<-.2).astype(int),
               (a["atr"][ids]>.05).astype(int),(a["vol"][ids]>=1.).astype(int),
               (a["r5"][ids]<-.10).astype(int),bit(a[ids],30).astype(int),bit(a[ids],36).astype(int)])
    curve,_,_=horizon(m,t,h)
    cand=curve[:,chosen]
    target=np.column_stack([cand[-1]>0,drawdown(cand.T+1.,axis=1)>.15,cand[-1]<-.1]).astype(float)
    all_eq=curve[:,a["valid"]>0]
    market=np.array([(all_eq[-1]>0).mean(),(drawdown(all_eq.T+1.,axis=1)>.15).mean(),
                     (all_eq[-1]<-.1).mean()])
    return dict(t=t,ids=ids,period="old" if t<m.cut else "full",date=m.days[t],h=h,
                context=context,group=group,y=target,market=market,returns=cand[-1])


def probabilities(train,ids,context,group):
    # No outcome / subsequent price of the queried window is passed into this function.
    r=np.stack([e["y"].mean(0) for e in train])
    f=r.mean(0)
    baseline=np.stack([e["market"] for e in train]).mean(0)
    strength=np.stack([e["context"] for e in train])
    scores=np.linalg.norm(strength-context,axis=1)
    target=np.vstack([e["y"] for e in train])
    train_ids=np.concatenate([e["ids"] for e in train])
    attrs=np.vstack([e["group"] for e in train])
    w=np.concatenate([np.full(len(e["y"]),1/len(e["y"])) for e in train])
    ticker=np.repeat(f[None,:],len(ids),axis=0)
    for rix,i in enumerate(ids):
        matches=target[train_ids==i]
        ticker[rix]=(5*f+matches.sum(0))/(5+len(matches))
    # Pool one-dimensional conditional rates with five market windows of prior weight.
    weighted=np.zeros_like(ticker)
    for j in range(group.shape[1]):
        for key in np.unique(group[:,j]):
            past=attrs[:,j]==key
            sub=((w[past,None]*target[past]).sum(0)+5*f)/(w[past].sum()+5)
            weighted[group[:,j]==key]+=sub/group.shape[1]
    equal=lambda v:np.broadcast_to(v,(len(ids),3)).copy()
    recent=r[-10:].mean(0)
    matched=r[np.argsort(scores)[:10]].mean(0)
    return {"half":equal(np.full(3,.5)),"market":equal(baseline),"history":equal(f),
            "recent":equal(recent),"similar":equal(matched),"stock":ticker,
            "attributes":weighted,"shared":.5*(equal(matched)+weighted)}


def main():
    s=Study()
    all_rows=[];names=[]
    for h in HORIZONS:
        past=[]
        for period in ("old","full"):
            for t in anchors(s.f,*dates(s.m,period),h,0,"dual"):
                guard()
                case=make_event(s,t,h)
                if not len(case["ids"]):continue
                known=[z for z in past if z["t"]+h<=t]
                if period=="full" and len(known)>=12:
                    assert max(z["t"]+h for z in known)<=t
                    methods=probabilities(known,case["ids"],case["context"],case["group"])
                    for method,p in methods.items():
                        for k,label in enumerate(["profit","draw15","loss10"]):
                            yy=case["y"][:,k]
                            pp=p[:,k]
                            assert np.isfinite(pp).all() and (pp>=0).all() and (pp<=1).all()
                            prob=np.clip(pp,.01,.99)
                            true=yy.mean()
                            brier=((yy-pp)**2).mean()
                            nll=(-yy*np.log(prob)-(1-yy)*np.log(1-prob)).mean()
                            all_rows.append(dict(t=t,date=case["date"],h=h,n=len(yy),
                                trained=len(known),last=s.m.days[known[-1]["t"]+h],method=method,
                                label=label,expected=pp.mean(),actual=true,cal_error=pp.mean()-true,
                                absolute=abs(pp.mean()-true),brier=brier,logscore=nll,
                                within_sd=pp.std(),above=((yy[pp>np.median(pp)].mean()-true)
                                     if (pp>np.median(pp)).sum() else np.nan)))
                    if h==20:
                        for j,i in enumerate(case["ids"]):
                            names.append(dict(date=case["date"],symbol=s.m.names[i],
                                n_training=len(known),preceding=sum(i in z["ids"] for z in known),
                                historical=methods["history"][j,0],same_ticker=methods["stock"][j,0],
                                attributes=methods["attributes"][j,0],actual=case["y"][j,0],
                                carry=case["returns"][j]))
                past.append(case)
    d=pd.DataFrame(all_rows)
    d.to_csv(OUT/"probability_events.csv",index=False)
    pd.DataFrame(names).to_csv(OUT/"probability_prefix.csv",index=False)
    rng=np.random.default_rng(910)
    aa=[]
    for (h,label),df in d.groupby(["h","label"]):
        yy=np.sort(df.date.str[:4].astype(int).unique())
        ref=df[df.method=="history"].set_index("t")
        blocks=rng.integers(0,len(yy),size=(20000,(len(yy)+1)//2))
        yr=np.stack([blocks,(blocks+1)%len(yy)],axis=2).reshape(len(blocks),-1)[:,:len(yy)]
        for method,g in df.groupby("method"):
            delta=g.set_index("t").brier-ref.brier
            w=delta.groupby(ref.date.str[:4].astype(int))
            counts=w.size().to_numpy()[yr].sum(1)
            repl=w.sum().to_numpy()[yr].sum(1)/counts
            aa.append(dict(h=h,label=label,method=method,windows=len(g),expected=g.expected.mean(),
                actual=g.actual.mean(),brier=g.brier.mean(),logscore=g.logscore.mean(),
                delta=delta.mean(),lo=np.quantile(repl,.025),hi=np.quantile(repl,.975),
                bias=g.cal_error.mean(),mean_abs=g.absolute.mean(),within_sd=g.within_sd.mean(),
                high_score_lift=g.above.mean(),obs10=g.actual.quantile(.1),obs90=g.actual.quantile(.9)))
    result=pd.DataFrame(aa)
    result.to_csv(OUT/"probability.csv",index=False)
    print(result.query("h==20 & label=='profit'")[["method","expected","actual","brier","delta","lo","hi"]].round(4))


if __name__=="__main__":main()
