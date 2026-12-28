"""Paired-day comparison of all ten hypotheses. No ranking on the late slice."""
from force_lab import *

def arms(r,a,side):
    same=r["code"]*side>0
    efi=r["code"]==4*side
    price=a["price"]==4*side
    both=a["div_side"]==side
    far=(-side*r["d"]>=.10)|(-side*r["d"]>=3*r["atr"])
    onset=a["first"]==side
    high=a["ext"]==side
    new=a["reclaim_low" if side>0 else "reclaim_high"]
    response=(a["recover"]==side)&(r["code"]!=0)
    location=a["where"] if side==1 else 1.-a["where"]
    levels=[
        ((efi|price)&~(efi&price),efi),
        (both,a["fpos"]>0),
        (a["price_side"]==side,a["ppos"]>0),
        (both,a["vpos"]>0),
        (new>0,new==2),
        (onset,a["yesterday"]*side>=2.),
        (same,high),
        (response,a["cross"]==side),
        (high&np.isfinite(location),location>=.5),
        (both&far,a["fpos"]>0)]
    return {k:(m&c,m&~c) for k,(m,c) in zip(HYP,levels)}


def tables(q):
    ev=events();a=lab()
    assert len(ev)==len(a)
    cache=np.zeros((2,len(HYP),4,2,q.T,6),float)
    start=time.monotonic()
    for p in range(0,len(ev),500000):
        sl=slice(p,p+500000)
        take=(a["ready"][sl]>0)
        x=ev[sl][take];feat=a[sl][take];t=x["t"]
        for j,side in enumerate(SIDES):
            masks=arms(x,feat,side)
            for u,h in enumerate(H):
                ok=clock(x,side,u,q.T)
                y,net=direction(x["ret"][:,u],side)
                blocked=(x["marks"]&(1<<(u+4*j)))==0
                for k,name in enumerate(HYP):
                    for b,mask in enumerate(masks[name]):
                        ix=np.flatnonzero(ok&mask)
                        dt=t[ix];raw=y[ix];after=net[ix]
                        for m,val in enumerate([None,raw,raw>1.e-12,after,after>1.e-12,blocked[ix]]):
                            cache[j,k,u,b,:,m]+=np.bincount(dt,weights=val,minlength=q.T)
        if p%2000000==0:print("aggregate",p,round(time.monotonic()-start,1),flush=True)
    np.save(OUT/"comparisons.npy",cache)
    return cache


def summary(q,cache):
    rows=[];years=[]
    for period in ERAS:
        lo,hi=q.span(period)
        for j,side in enumerate(SIDES):
            for k,key in enumerate(HYP):
                for u,h in enumerate(H):
                    left,right=cache[j,k,u,:,lo:hi-h]
                    for col,metric in [(1,"ret"),(2,"win")]:
                        primary=period=="test" and h==20 and col==1
                        e,spread=contrast(left,right,col,h,primary)
                        paired=(left[:,0]>0)&(right[:,0]>0)
                        meta=dict(period=period,side=side,key=key,horizon=h,metric=metric)
                        rows.append(dict(**meta,**e,case_n=int(left[:,0].sum()),
                           control_n=int(right[:,0].sum()),
                           share=left[:,0].sum()/max(1,(left[:,0]+right[:,0]).sum()),
                           case_all=descriptive(left).get(metric,np.nan),
                           control_all=descriptive(right).get(metric,np.nan),
                           enough=e["days"]>=100 and min(e["left_n"],e["right_n"])>=500))
                        if period in ("early","test") and col==1 and h==20:
                            for year in np.unique(q.years[lo:hi-h]):
                                use=paired&(q.years[lo:hi-h]==year)
                                if use.any():years.append(dict(**meta,year=year,days=int(use.sum()),delta=spread[use].mean()))
    d=pd.DataFrame(rows)
    core=(d.metric=="ret")&(d.horizon==20)
    primary=core&(d.period=="test")
    assert primary.sum()==20
    d.loc[primary,"holm"]=holm(d.loc[primary,"p"].fillna(1.))
    scores=d[primary].copy().set_index(["side","key"])
    for period in ["early","middle","late","old"]:
        x=d[core&(d.period==period)].set_index(["side","key"])
        scores[period]=x["diff"]
    scores["stable"]=scores.enough&(scores.holm<.05)
    for period in ["early","middle","late"]:scores["stable"]&=scores["diff"]*scores[period]>0
    save(d,"contrasts")
    save(pd.DataFrame(years),"annual")
    save(scores.reset_index(),"main20")
    print(scores.reset_index()[
      "side key days left_n right_n left right diff lo hi holm early middle late old stable".split()].round(5).to_string(index=False))


if __name__=="__main__":
    q=Study()
    summary(q,tables(q))
