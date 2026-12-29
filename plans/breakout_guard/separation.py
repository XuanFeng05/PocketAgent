"""Directional discrimination, distinct from price appreciation earned by acting."""
from guard_accounts import *
from guard_features import get_features
from event_model import forecast


def ranked(y,v,t):
    # Equal scores count as .5 and dates without both outcomes cannot make a pair.
    r=pd.Series(v).rank(method="average").to_numpy()
    pos=int(y.sum());neg=len(y)-pos
    if pos==0 or neg==0:return {}
    auc=(r[y].sum()-pos*(pos+1)/2)/(pos*neg)
    p=np.bincount(t,weights=y.astype(float));n=np.bincount(t)-p
    a=pd.Series(v).groupby(t).rank(method="average").to_numpy()
    pairs=np.bincount(t,weights=a*y)-p*(p+1)/2
    matched=p*n
    ok=matched>0
    u=np.divide(pairs,matched,out=np.full_like(pairs,np.nan),where=ok)
    z=hac(u,120)
    return dict(n=len(y),up=pos,down=neg,up_rate=pos/len(y),auc=auc,days=ok.sum(),matched=np.nanmean(u),
       by_pairs=pairs.sum()/matched.sum(),lo=z["lo"],hi=z["hi"])


def analyze(m,b):
    d=b.tape;f=get_features(b)
    y=pd.read_parquet(OUT/(b.period+"_outcomes.parquet"))
    z=forecast(m,b,f);score=z.up-z.down
    label=(y.run60==1)|(y.fail60==1)
    clock=d.signal.to_numpy()-b.lo
    data=[]
    for group,extra in [("all",f.s>=0),("breakout",f.new60),("rapid",f.new60&f.highday&(f.r5>.10+1.e-10))]:
        ready=(label&~d.initial&extra&score.notna()).to_numpy()
        for k,u in [("up_minus_down",score),("up",z.up),("no_fall",-z.down),
                   ("hold_log",z.hold60),("C",d.score),("low_volume",-f.vol),("medium_lead",f.lead)]:
            metric=ranked(y.run60.to_numpy()[ready]==1,u.to_numpy()[ready],clock[ready])
            data.append(dict(period=b.period,group=group,predictor=k,**metric))
    feat=[]
    for key,uv in [("up_minus_down",score),("C",d.score)]:
        for yr in sorted(d.year.unique()):
            r=(label&~d.initial&f.new60&score.notna()&d.year.eq(yr)).to_numpy()
            if r.sum()<10:continue
            feat.append(dict(period=b.period,year=yr,predictor=key,
                      **ranked(y.run60.to_numpy()[r]==1,uv.to_numpy()[r],clock[r])))
    return data,feat


def balanced_barriers(m):
    """Use symmetric price thresholds to separate continuation from extra downside."""
    levels=[];gaps=[]
    for name in ["dev","early","late","full"]:
        d=pd.read_parquet(OUT/(name+"_base.parquet"))
        f=pd.read_parquet(OUT/(name+"_features.parquet"))
        y=pd.read_parquet(OUT/(name+"_outcomes.parquet"))
        choose=f.new60&~d.initial&y.run20.notna()
        z=f[choose];v=y[choose];t=z.t.to_numpy()
        fast=(z.highday&(z.r5>.10+1.e-10)).to_numpy()
        for group,mask in [("fast",fast),("other",~fast)]:
            a=v[mask]
            levels.append(dict(period=name,group=group,n=len(a),days=len(np.unique(t[mask])),
                up=a.run20.mean(),down=a.fail20.mean(),neither=(1-a.run20-a.fail20).mean(),
                up_count=int(a.run20.sum()),down_count=int(a.fail20.sum()),mean_change=a.f20.mean()))
        # Pair the same number on each side within every cell. Then give dates equal weight.
        board=z.board.to_numpy()
        vol=np.searchsorted([.03,.045,.06],z.atrp.to_numpy())
        for style,key in [("date",t),("board",t*3+board),("risk",(t*3+board)*4+vol)]:
            sid,idx=np.unique(key,return_inverse=True)
            day=sid//{"date":1,"board":3,"risk":12}[style]
            for metric in ("run20","fail20","f20"):
                val=v[metric].to_numpy();available=np.isfinite(val)
                def collect(mask):
                    x=mask&available
                    n=np.bincount(idx[x],minlength=len(sid))
                    return n,np.bincount(idx[x],weights=val[x],minlength=len(sid))/np.maximum(n,1)
                a,price=collect(fast);b,base=collect(~fast)
                sizes=np.minimum(a,b)
                n=np.bincount(day,weights=sizes,minlength=m.n)
                def means(x):
                    tot=np.bincount(day,weights=x*sizes,minlength=m.n)
                    return np.divide(tot,n,out=np.full(m.n,np.nan),where=n>0)
                l=means(price);r=means(base)
                test=hac(l-r,40)
                gaps.append(dict(period=name,matching=style,metric=metric,n=int(sizes.sum()),
                      fast=np.nanmean(l),other=np.nanmean(r),**test))
    save(pd.DataFrame(levels),"balanced_barriers")
    save(pd.DataFrame(gaps),"balanced_pairs")


def detail(m):
    rec=[];windows=[]
    for key in ("dev","late","early","full"):
        d=pd.read_parquet(OUT/(key+"_base.parquet"));f=pd.read_parquet(OUT/(key+"_features.parquet"))
        y=pd.read_parquet(OUT/(key+"_outcomes.parquet"))
        at_open=(d.sold==d.signal+1)&~d.initial
        gap=d.exit_price/f.close-1
        for cat,grp in [("all",f.s>=0),("new60",f.new60),
          ("fast",f.new60&f.highday&(f.r5>.10+1.e-10)),("volclose",(f.vol>=3)&(f.clv<.5)),
          ("lowlock",f.new60&(f.vol<1)&f.lock)]:
            act=at_open&grp
            a=gap[act];z=y.f1[act]
            rec.append(dict(period=key,group=cat,n=act.sum(),gap=a.mean(),median_gap=a.median(),intraday=z.mean(),
                intraday_wins=(z>1.e-10).mean(),combined=((1+a)*(1+z)-1).mean(),next=y.o1[act].mean()))
        if key!="full":continue
        x=pd.read_parquet(OUT/"full/ledgers.parquet")
        for name,rows in x.groupby("policy"):
            v=rows.reset_index(drop=True)
            for seg,scope in [("total",~d.initial),("closed",(~d.initial)&d.closed),
                              ("pending",(~d.initial)&~d.closed),("changed",(~d.initial)&v.chosen&d.closed)]:
                q=v[scope]
                windows.append(dict(rule=name,sample=seg,n=len(q),skip=(q.out==q.back).sum(),
                    up=(q.change>1.e-10).sum(),lost=(q.share_log< -1.e-10).sum(),benefit=(q.share_log>1.e-10).sum(),
                    up10=(q.change>=.10-1.e-10).sum(),up20=(q.change>=.20-1.e-10).sum(),
                    up50=(q.change>=.50-1.e-10).sum(),down10=(q.change<=-.10+1.e-10).sum(),
                    down20=(q.change<=-.20+1.e-10).sum()))
    save(pd.DataFrame(rec),"open_vs_close");save(pd.DataFrame(windows),"window_counts")


if __name__=="__main__":
    with study_command(OUT):
        m=Market();rows=[];years=[]
        for p in ["early","dev","late"]:
            x,y=analyze(m,reference(m,p));rows+=x;years+=y
        t=pd.DataFrame(rows)
        save(t,"discrimination");save(pd.DataFrame(years),"discrimination_years");detail(m);balanced_barriers(m)
        print(t[t.predictor=="up_minus_down"][["period","group","n","up_rate","auc","matched","lo","hi"]].round(4).to_string(index=False))
