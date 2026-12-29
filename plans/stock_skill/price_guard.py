"""An ATR re-entry guard after a risk sale. Compare event windows AND full paths."""
from risk_check import *
TRIALS=[Trial("hold",risk=-1),Trial("middle"),Trial("atr1",atr=1),Trial("atr2",atr=2)]


def advance(p,s,sold,back,level):
    """An early entry must be strictly before the unmodified purchase."""
    seen=slice(sold,back-1);at=slice(sold+1,back)
    ok=((p["flag"][seen,s]&VALID)>0)&((p["flag"][at,s]&BUY)>0)
    j=np.flatnonzero(ok&(p["close"][seen,s]>level))
    return sold+int(j[0])+1 if len(j) else back


def frozen(q,p):
    d=pd.read_parquet(OUT/"recovery_intervals.parquet")
    a=d[~d.initial&d.closed].reset_index(drop=True)
    s=a.s.to_numpy();t=a.signal.to_numpy();price=a.exit_price.to_numpy()
    vol=p["atr"][t+1,s]*p["close"][t,s]
    np.testing.assert_allclose(vol,q.f["atr"][s,t]*p["close"][t,s],atol=1.e-10)
    assert np.isfinite(vol).all() and (vol>=0).all()
    logs=[];summary=[]
    for n in (1,2):
        floor=price+n*vol
        early=np.array([advance(p,k,b,c,r) for k,b,c,r in zip(s,a.sold,a.back,floor)])
        proposed=p["open"][early,s]
        scale=a.in_price.to_numpy()/proposed
        improved=scale>1.+1.e-10;worse=scale<1.-1.e-10
        change=proposed/price-1
        shifted=early<a.back.to_numpy()
        assert (early>a.sold.to_numpy()).all()
        assert (shifted|(~improved&~worse)).all()
        added=scale-1
        summary.append(dict(atr=n,n=len(a),early=int(shifted.sum()),saved=int(improved.sum()),cost=int(worse.sum()),
          equal=int((shifted&~improved&~worse).sum()),fraction=improved[shifted].mean(),
          positive=added[improved].mean(),negative=added[worse].mean(),net=added[shifted].mean(),
          geometric=np.expm1(np.log(scale[shifted]).mean()),
          missed10=(change>.10).mean(),was10=(a.change>.10).mean(),
          missed20=(change>.20).mean(),was20=(a.change>.20).mean(),
          over50=int((change>.50).sum()),over50_old=int((a.change>.50).sum()),
          no_longer_over20=int(((a.change>.20)&(change<=.20)).sum()),
          new_over20=int(((a.change<=.20)&(change>.20)).sum()),
          duration=np.mean(early-a.sold),base_duration=a.span.mean()))
        logs.append(pd.DataFrame(dict(s=s,atr=n,sale=a.sold,back=a.back,earlier=early,barrier=floor,
                  before=a.change,after=change,shares=added)))
    logs=pd.concat(logs,ignore_index=True);logs.to_parquet(OUT/"price_events.parquet",index=False)
    ans=pd.DataFrame(summary);save(ans,"price_windows")
    print(ans.round(4).to_string(index=False))


def replay(q,p):
    rows=[];per=[]
    for tag,m,h,d in [("past",Historical(q,2014,2019),load("past_scores"),load("past_ema")),
                        ("later",q,load("history"),load("delta"))]:
        lo,hi=m.span("test")
        for yr in range(m.years[lo],m.years[hi-1]+1):
            _,first,end,s,_=cohort(m,p,h,yr)
            detail=test_paths(m,p,h,d,s,np.full(len(s),first),end,TRIALS)
            v=detail[detail.rule=="middle"]
            for label,u in detail.groupby("rule"):
                gap=u.value.to_numpy()-v.value.to_numpy()
                rows.append(dict(tag=tag,year=yr,rule=label,n=len(u),mean=u.value.mean()-1,base=v.value.mean()-1,
                       diff=gap.mean(),dd=u.dd.mean(),dd_diff=u.dd.mean()-v.dd.mean(),active=u.active.mean(),
                       better=(gap>1.e-10).mean(),worse=(gap< -1.e-10).mean()))
    data=pd.DataFrame(rows)
    for tag,src in [("later","reentry_years"),("past","reentry_past_years")]:
        ref=read(src)
        actual=data[(data.rule=="middle")&(data.tag==tag)].sort_values("year")
        np.testing.assert_allclose(actual["mean"],ref[ref.rule=="middle"].sort_values("year")["mean"],atol=1.e-10)
    save(data,"price_years")
    tab=data.groupby(["tag","rule"]).agg(ret=("mean","mean"),base=("base","mean"),diff=("diff","mean"),
                     dd_diff=("dd_diff","mean"),years_up=("diff",lambda s:(s>1.e-10).sum())).reset_index()
    save(tab,"price_groups");print(tab.round(4).to_string(index=False))
    s,first,ok=participation(q,p,h);s=s[ok];first=first[ok]
    v=test_paths(q,p,h,d,s,first,hi-1,TRIALS)
    static=pd.read_parquet(OUT/"reentry_long.parquet",filters=[("rule","=","middle")]).sort_values("s")
    anchor=v[v.rule=="middle"].sort_values("s")
    np.testing.assert_allclose(anchor.value,static.ret+1,atol=1.e-10)
    years=static.years.to_numpy()
    for name,u in v.groupby("rule"):
        u=u.sort_values("s")
        assert np.array_equal(u.s,s)
        g=np.where(years>=1.,u.value.to_numpy()**(1/np.maximum(years,1.))-1,np.nan)
        base=static.annual.to_numpy()
        f=pd.DataFrame(dict(s=s,symbol=static.symbol.to_numpy(),rule=name,annual=g,base=base,
                     dd=u.dd.to_numpy(),base_dd=static.dd.to_numpy(),buys=u.buys.to_numpy(),active=u.active.to_numpy(),
                     start=first,years=years))
        per.append(f)
    f=pd.concat(per,ignore_index=True)
    f.to_parquet(OUT/"price_compare.parquet",index=False)
    save(f[f.symbol.isin(["002230.SZ","002290.SZ"])],"price_focus")
    stats=[]
    for group,v in [("initial",f[f.start==lo+1]),("later",f[(f.start>lo+1)&(f.years>=3)])]:
        for label,y in v.groupby("rule"):
            diff=y.annual-y.base
            stats.append(dict(group=group,rule=label,n=len(y),annual=y.annual.median(),dd=y.dd.median(),
                mean_gap=diff.mean(),med_gap=diff.median(),better=(diff>1.e-10).mean(),
                worse=(diff< -1.e-10).mean(),improve=(y.dd>y.base_dd+1.e-10).mean(),
                active=y.active.mean(),trades=(y.buys/y.years).mean()))
    z=pd.DataFrame(stats);save(z,"price_long");print(z.round(5).to_string(index=False))


if __name__=="__main__":
    q=Study();p=panel()
    frozen(q,p);replay(q,p)
