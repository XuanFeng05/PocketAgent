"""Condition on both the current spike and the previous twenty observed volume ratios."""
from force_bench import *
from force_match import grids,att,two_way
from pairing import load_sets


def daily(t,y,n):
    metrics=[None,y,y<=-.10+1.e-12,y>=.10-1.e-12,y>1.e-12,np.clip(y,-.3,.3)]
    return np.stack([np.bincount(t,weights=v,minlength=n) for v in metrics],axis=1)


def split(first,repeat):
    return {
        "repeat_vs_first":(first&repeat,first&~repeat),
        "recent_given_normal":(~first&repeat,~first&~repeat),
        "today_given_recent":(first&repeat,~first&repeat),
        "first_vs_neither":(first&~repeat,~first&~repeat),
        "prior_vs_none":(repeat,~repeat),
        "today_vs_none":(first,~first)}


def matched(t,y,n,d,fields):
    """Return the same pair of date weights for return and ending-loss indicators."""
    a,b=att(t,y,n,d,fields)
    left=np.zeros_like(a);right=np.zeros_like(b)
    left[:,:2]=a[:,:2];right[:,:2]=b[:,:2]
    c,g=att(t,(y<=-.10+1.e-12).astype(float),n,d,fields)
    np.testing.assert_array_equal(c[:,0],a[:,0])
    left[:,2]=c[:,1];right[:,2]=g[:,1]
    return left,right


def inspect(q,records,feature,history,period,side,h):
    lo,hi=q.span(period);n=hi-lo-h;j=H.index(h)
    use=(records["t"]>=lo)&(history["complete40"]>0)&(records["code"]*side>0)&clock(records,side,j,hi)
    ix=np.flatnonzero(use)
    t=records["t"][ix].astype(int)-lo;y=records["ret"][ix,j]
    v=history["shock"][ix]>0;p=history["v_time20"][ix]
    main=dict(period=period,side=side,horizon=h)
    bins={"first":v&(p==0),"repeat":v&(p>0),"none":~v&(p==0),"prior_only":~v&(p>0)}
    cells=[];tests=[];annual=[]
    for k,mask in list(bins.items())+[(f"count_{count}_{today}",(np.minimum(p,3)==count)&(v==today))
                                       for count in range(4) for today in (0,1)]:
        x=daily(t[mask],y[mask],n)
        good=x[:,0]>0
        if not good.any():continue
        ret,loss,gain,up,trim=(x[good,1:]/x[good,0,None]).mean(axis=0)
        cells.append(dict(**main,group=k,obs=int(mask.sum()),dates=int(good.sum()),ret=ret,loss=loss,gain=gain,
                          up=up,trim=trim,median=np.median(y[mask]),event=y[mask].mean()))
    for k,(l,r) in split(v,p>0).items():
        a=daily(t[l],y[l],n);b=daily(t[r],y[r],n)
        for m,label in [(1,"ret"),(2,"loss"),(3,"gain"),(4,"up"),(5,"trim")]:
            e,spread=contrast(a,b,m,h,period=="test" and h==20 and m<=2)
            tests.append(dict(**main,key=k,metric=label,method="day",coverage=1.,**e))
            if period in ("test","early") and m in (1,2) and h==20:
                dates=q.years[lo:hi-h]
                for yr in np.unique(dates):
                    series=spread[dates==yr]
                    annual.append(dict(**main,key=k,metric=label,year=yr,diff=np.nanmean(series)))
        if h!=20 or k not in ("repeat_vs_first","recent_given_normal","today_given_recent","first_vs_neither"):continue
        ok=l|r;ids=ix[ok];d=l[ok]
        x=records[ids];aux=history[ids]
        grid=grids(q,x,feature[ids],aux)
        options={"path":grid["path"]}
        if period=="test":
            if k in ("repeat_vs_first","recent_given_normal"):options["path_vol"]=grid["path_vol"]
            if k in ("today_given_recent","first_vs_neither"):options["path_force"]=grid["path_force"]
        if period not in ("test","early","late"):options={}
        for label,fields in options.items():
            a,b=matched(t[ok],y[ok],n,d,fields)
            for m,name in ((1,"ret"),(2,"loss")):
                e,_=contrast(a,b,m,h)
                tests.append(dict(**main,key=k,metric=name,method=label,coverage=a[:,0].sum()/d.sum(),**e))
        if period=="test":
            f=two_way(t[ok],x["s"],y[ok],d,n,h)[0]
            tests.append(dict(**main,key=k,method="stocks",**f))
            marks=x["marks"];p0=x["entry"]
            clean=(abs(x["move"])<.095)&((marks&(1<<(j+8)))==0)&((p0&(BUY|SELL))==(BUY|SELL))
            dt=t[ok];dy=y[ok]
            first=clean&d;control=clean&~d
            a=daily(dt[first],dy[first],n);b=daily(dt[control],dy[control],n)
            for m,name in ((1,"ret"),(2,"loss")):
                e,_=contrast(a,b,m,h)
                tests.append(dict(**main,key=k,metric=name,method="clean",coverage=first.sum()/d.sum(),**e))
            z=x["s"].astype("i4")*q.T+x["t"]
            for method in ["either_side"]:
                selected=np.zeros(len(x),bool);last=-10000
                for pos,when in enumerate(z.tolist()):
                    if when>=last+h:
                        selected[pos]=True;last=when
                a=daily(dt[selected&d],dy[selected&d],n)
                b=daily(dt[selected&~d],dy[selected&~d],n)
                for m,name in ((1,"ret"),(2,"loss")):
                    e,_=contrast(a,b,m,h)
                    tests.append(dict(**main,key=k,metric=name,method="thin",coverage=(selected&d).sum()/d.sum(),**e))
        del x,aux,grid
    return tests,cells,annual


def main():
    q=Study();a=events();ft=lab();b=bench()
    tests=[];cells=[];annual=[]
    for p in ["test","early","late","old","middle","full"]:
        for s in SIDES:
            for h in ([20,5,10,60] if p=="test" else [20]):
                u,v,w=inspect(q,a,ft,b,p,s,h)
                tests.extend(u);cells.extend(v);annual.extend(w)
            save(pd.DataFrame(tests),"volume_checks")
            save(pd.DataFrame(cells),"volume_groups")
            print(p,s,flush=True)
    d=pd.DataFrame(tests)
    main=(d.period=="test")&(d.method=="day")&(d.horizon==20)&d.metric.isin(["ret","loss"])&d.key.isin(
          ["repeat_vs_first","recent_given_normal","today_given_recent"])
    assert int(main.sum())==12
    d.loc[main,"holm"]=holm(d.loc[main,"p"])
    save(d,"volume_checks");save(d[main],"volume12")
    save(pd.DataFrame(annual),"volume_years")
    print(d[main]["side key metric left right diff lo hi holm".split()].round(5).to_string(index=False))


if __name__=="__main__":main()
