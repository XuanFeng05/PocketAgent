"""Small supervised diagnostics on warning dates. No future values or stock ID in predictors."""
from guard_features import *
from guard_ops import *

FIELDS="""r1 r3 r5 r10 r20 r60 r120 x5 x20 x60 x120 lead atrp clv highday lock openlock
body upper lower spread gap bias rsi z vol vol5 previous_volume liq below advance priorlock firstlock
streak up5 trend5 atr_jump retreat break20 break60 break250 margin20 margin60 age60
band20 band60 band250 above hold_high tested quiet efficiency score market5 market20 market60""".split()
TARGETS=["up","down","y20","y60","delay5","hold60"]


def inputs_x(m,b,f):
    t=f.t.to_numpy()
    a=f.assign(score=b.tape.score,market5=m.index[t]/m.index[t-5]-1,market20=m.index[t]/m.index[t-20]-1,
               market60=m.index[t]/m.index[t-60]-1)
    a.loc[a.n250<210,["break250","band250"]]=np.nan
    return a[FIELDS].to_numpy(float)


def encode(x,probes):
    # A fixed rank map from the training history. No test-time global normalisation.
    n,d=x.shape
    v=np.zeros_like(x)
    for j in range(d):
        ok=np.isfinite(x[:,j])
        p=probes[:,j]
        if np.isfinite(p).any():
            v[ok,j]=(np.searchsorted(p,x[ok,j],side="left")+np.searchsorted(p,x[ok,j],side="right"))/len(p)-1
    return np.column_stack([np.ones(n),v,v*v])


def pred_y(m,b,y):
    z=b.tape;u=z.sold.to_numpy();s=z.s.to_numpy();t=z.signal.to_numpy()
    # Censor at the 60th close if still in cash. No need to wait for later recoveries.
    j=np.minimum(u+59,b.hi-1)
    price=np.where(z.back<=j,z.in_price,m.c[j,s])
    log60=np.log(price/z.exit_price)+np.where(z.back<=j,np.log(1.001/.999),0.)
    extension=make(m,b,"delay",defer(m,b,"fixed",5))
    out=np.column_stack([y.run60,y.fail60,np.log1p(y.f20).clip(-.35,.35),
                         np.log1p(y.f60).clip(-.55,.55),extension.delta.clip(-.24,.24),log60.clip(-.55,.55)])
    ok=(u+59<b.hi)&np.isfinite(out).all(axis=1)&~z.initial.to_numpy()
    return out[ok],ok


def train(m,head,until):
    b=reference(m,(head,until-1))
    f=features(m,b);y=outcomes(m,b)
    target,ok=pred_y(m,b,y)
    signals=f.t.to_numpy()[ok]
    x=inputs_x(m,b,f)[ok]
    probes=np.nanquantile(x,np.arange(.01,1,.01),axis=0)
    x=encode(x,probes)
    counts=np.bincount(signals)
    w=1/np.sqrt(counts[signals]);w/=w.sum()
    A=x.T@(x*w[:,None]);Z=x.T@(target*w[:,None]);reg=np.eye(x.shape[1])*.035;reg[0,0]=0
    beta=np.linalg.solve(A+reg,Z)
    prediction=x@beta
    quantiles=np.quantile(prediction,np.arange(.01,1,.01),axis=0)
    assert np.max(b.tape.sold.to_numpy()[ok]+59)<m.jan(until)
    return dict(probes=probes,beta=beta,quantiles=quantiles,
       first_date=m.days[signals.min()],last_date=m.days[signals.max()],
       last_label=m.days[np.max(b.tape.sold.to_numpy()[ok]+59)],n=int(len(signals)),dates=int((counts>0).sum()))


def fit_all(m,early=False):
    rows=[]
    head=2014 if early else 2019
    for until in range(head+2,2019 if early else 2025):
        obj=train(m,head,until)
        a={n:obj.pop(n) for n in ("probes","beta","quantiles")}
        np.savez(OUT/"fits"/f"v{until}.npz",**a)
        rows.append(dict(forecast_from=until,**obj))
        print(until,obj,flush=True)
    save(pd.DataFrame(rows),"fits/warmup" if early else "fits/training")


def forecast(m,b,f,mode="normal"):
    year=m.years[f.t.to_numpy()]
    # Keep end-2023 coefficients fixed throughout the later period.
    years=np.minimum(year,2024)
    if mode=="dev_fixed":years=np.minimum(year,2021)
    x=inputs_x(m,b,f)
    a=np.full((len(f),2*len(TARGETS)),np.nan)
    for when in np.unique(years):
        if when in (2014,2015,2019,2020):continue
        loc=years==when
        with np.load(OUT/"fits"/f"v{when}.npz",allow_pickle=False) as par:
            est=encode(x[loc],par["probes"])@par["beta"]
            a[loc,:len(TARGETS)]=est
            for j in range(len(TARGETS)):
                a[loc,len(TARGETS)+j]=np.searchsorted(par["quantiles"][:,j],est[:,j])/100
    return pd.DataFrame(a,columns=TARGETS+["q_"+k for k in TARGETS])


def diagnosis(m,b,f,labels):
    scores=forecast(m,b,f)
    d=b.tape
    cost=-sale_log(m,b,d.sold.to_numpy(),d.back.to_numpy())
    metrics=[]
    for k in TARGETS:
        v=scores["q_"+k].to_numpy()
        for name,ix in [("low",v<.10),("middle",(v>=.10)&(v<.90)),("high",v>=.90)]:
            take=ix&~d.initial.to_numpy()
            data=labels[take];a=take&d.closed.to_numpy()
            metrics.append(dict(period=b.period,target=k,level=name,events=take.sum(),n_valid=data.run60.notna().sum(),
              mean_val=scores.loc[take,k].mean(),main=data.run60.mean(),fail=data.fail60.mean(),
              y20=data.f20.mean(),y60=data.f60.mean(),n_done=a.sum(),sell_cost=cost[a].mean(),
              fly=(d.change[a]>=.2).mean(),fall=(d.change[a]<=-.1).mean()))
    out=pd.DataFrame(metrics);save(out,b.period+"_classifier")
    return scores,out


if __name__=="__main__":
    with study_command(OUT):
        m=Market();(OUT/"fits").mkdir(exist_ok=True,parents=True)
        phase="early" if "--early" in sys.argv else "dev"
        fit_all(m,early=phase=="early")
        b=reference(m,phase);f=get_features(b);y=pd.read_parquet(OUT/f"{phase}_outcomes.parquet")
        scores,tables=diagnosis(m,b,f,y)
        scores.to_parquet(OUT/f"{phase}_pred.parquet",index=False)
        print(tables[tables.level!="middle"][["target","level","events","main","fail","y20","y60","sell_cost","fly","fall"]].round(4).to_string(index=False))
