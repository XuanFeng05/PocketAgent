"""Same-day equal-side weighted fixed effects. A staged decomposition, not a causal model."""
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key]="1"
from force_bench import *
from force_clusters import matched


def wls(t,d,n,X,Y,lag=40):
    """Return net contrasts with a calendar HAC for each outcome. Only dates with both arms."""
    c1=np.bincount(t[d],minlength=n);c0=np.bincount(t[~d],minlength=n)
    ok=(c1[t]>0)&(c0[t]>0)
    tt=t[ok];arm=d[ok]
    w=.5/np.where(arm,c1[tt],c0[tt])
    def transform(v):
        return v-np.bincount(tt,weights=w*v,minlength=n)[tt]
    z=transform(arm.astype(float))
    y=np.column_stack([transform(v[ok]) for v in Y])
    if X:
        x=np.column_stack([transform(v[ok].astype(float)) for v in X])
        sw=np.sqrt(w)
        matrix=x*sw[:,None]
        gram=matrix.T@matrix
        rhs=x.T@(w[:,None]*np.column_stack([z,y]))
        coeff=np.linalg.lstsq(gram,rhs,rcond=1.e-10)[0]
        resid=np.column_stack([z,y])-x@coeff
        z=resid[:,0];y=resid[:,1:]
        err=np.max(np.abs(x.T@(w*z)))
        assert err<1.e-5,err
    wz=w*z
    denom=wz@z
    assert denom>1.e-6
    coefs=wz@y/denom
    cols=[]
    for coef,col in zip(coefs,y.T):
        score=np.bincount(tt,weights=wz*(col-coef*z),minlength=n)
        assert abs(score.sum())<1.e-7
        series=coef+n*score/denom
        e=hac(series,lag)
        assert abs(e["diff"]-coef)<1.e-9
        e.update(days=int(((c1>0)&(c0>0)).sum()),left_n=int(arm.sum()),right_n=int((~arm).sum()),
                  coverage=arm.sum()/d.sum(),fields=len(X))
        cols.append(e)
    return cols


def dummy(group):
    return [group==k for k in np.unique(group)[1:]]


def take(q,a,b,period,side):
    lo,hi=q.span(period);n=hi-lo-20
    sel=(a["t"]>=lo)&(a["code"]*side>0)&(b["complete40"]>0)&(b["shock"]>0)&clock(a,side,2,hi)
    r=a[sel];u=b[sel]
    t=r["t"].astype(int)-lo;v=r["ret"][:,2];d=u["v_time20"]>0
    return n,r,u,t,v,d


def assess(q,a,b,period,side):
    n,r,u,t,v,d=take(q,a,b,period,side)
    meta=dict(side=side,period=period)
    board=q.stocks.board.to_numpy()[r["s"]]
    band=np.searchsorted([.015,.02,.025,.03,.04,.05,.06,.08,.10],u["prev_atr"])
    def bins(data,thresholds):return dummy(np.searchsorted(thresholds,data))
    price=[-.098,-.07,-.05,-.03,-.02,-.01,-.0025,.0025,.01,.02,.03,.05,.07,.098]
    changes=[-.20,-.10,-.05,-.02,0,.02,.05,.10,.20]
    levels=[]
    volat=dummy(board)+dummy(band)
    path=volat+bins(r["move"],price)+bins(u["mom"],changes)+bins(u["prev_bias"],changes)
    ix=np.flatnonzero((a["t"]>=q.span(period)[0])&(a["code"]*side>0)&(b["complete40"]>0)&
                      (b["shock"]>0)&clock(a,side,2,q.span(period)[1]))
    width=lab()["width"][ix]
    full=path+bins(u["vol"],[2.25,2.5,3,4,5,7.5,10])+bins(u["size"],[5e7,1e8,2e8,5e8,1e9,2e9])+bins(
        width,[.02,.035,.05,.07,.10,.15])
    metrics=["ret","loss","gain","up"]
    for name,xx in [("day",[]),("atr",volat),("price",path),("volume",full)]:
        estimates=wls(t,d,n,xx,[v,(v<=-.1+1e-12).astype(float),(v>=.1-1e-12).astype(float),(v>1e-12).astype(float)])
        for metric,row in zip(metrics,estimates):
            levels.append(dict(**meta,metric=metric,method=name,**row))
    coarse=np.searchsorted([.02,.04,.06],u["prev_atr"])
    direction=np.searchsorted([-.05,-.02,0,.02,.05],r["move"])
    for method,fields in [("same_band",[(coarse,4)]),("same_board_atr",[(coarse,4),(board,3)]),
           ("same_move_atr",[(coarse,4),(direction,6)])]:
        g,h=matched(t,v,n,d,fields)
        for col,metric in [(1,"ret"),(2,"loss")]:
            e,_=contrast(g,h,col,20)
            levels.append(dict(**meta,metric=metric,method=method,coverage=g[:,0].sum()/d.sum(),**e))
    groups=[]
    for flag in (False,True):
        mask=d==flag
        def mean(x):
            use=t[mask];total=np.bincount(use)
            return np.nanmean(safe(np.bincount(use,weights=x[mask]),total))
        groups.append(dict(**meta,repeat=flag,n=int(mask.sum()),atr=mean(u["prev_atr"]),
                     width=mean(width),abs_move=mean(abs(r["move"])),volume=mean(u["vol"]),
                     prev_bias=mean(u["prev_bias"]),mom=mean(u["mom"])))
    return levels,groups


def main():
    q=Study();a=events();b=bench()
    rows=[];groups=[]
    for period in ["test","early","late","old"]:
        for s in SIDES:
            r,g=assess(q,a,b,period,s)
            rows+=r;groups+=g
        print(period,len(rows),flush=True)
    d=pd.DataFrame(rows)
    save(d,"stages");save(pd.DataFrame(groups),"covariates")
    base=read("volume12").query("key=='repeat_vs_first'").set_index(["side","metric"])
    view=d.query("period=='test' and metric in ['ret','loss']")
    for r in view[view.method=="day"].itertuples():
        np.testing.assert_allclose(base.loc[(r.side,r.metric),"diff"],r.diff,atol=1e-12)
    print(view.pivot(index=["method","side"],columns="metric",values="diff").round(5).to_string())


if __name__=="__main__":main()
