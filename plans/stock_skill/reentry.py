"""Re-entry after a risk exit, and an accounting identity for shares lost or saved."""
from continuous import *
from old_window import Historical
REENTER=[Rule("hold","hold"),Rule("C_avoid","avoid"),
         Rule("clear","avoid",recovery=.10),Rule("middle","avoid",recovery=.50),
         Rule("after20","avoid",recovery=.10,lockdays=20)]


def re_entry(q):
    run(q,REENTER,name="reentry",collect=False)
    old=Historical(q,2014,2019)
    run(old,REENTER,name="reentry_past",archive=(load("past_scores"),load("past_ema")),collect=False)
    u=continuous(q,REENTER,name="reentry_long")
    assert (u.sells<=u.signals).all() and (u.buys<=1+u.sells).all()
    # First two paths must reproduce the unmodified accounts exactly.
    d=pd.read_parquet(OUT/"continuous.parquet",filters=[("rule","in",["hold","C_avoid"])])
    v=d.merge(u,on=["s","rule"],validate="one_to_one")
    assert len(v)==len(d)
    for k in ("ret","exposure","dd","buys","sells"):np.testing.assert_allclose(v[k+"_x"],v[k+"_y"])
    recent=read("reentry_summary")
    print(recent[recent.scope=="all"][["rule","mean","edge","draw","invest","turnover","up"]].round(5).to_string(index=False))


def episodes(q):
    a=pd.read_parquet(OUT/"continuous_activity.parquet")
    e=a.loc[a.event>1].sort_values(["s","t"]).reset_index(drop=True)
    d=pd.read_parquet(OUT/"continuous.parquet",filters=[("rule","=","C_avoid")])
    p=panel();end=q.T-1
    keep=e.event.isin([2,4])
    assert (e.groupby("s").cumcount()%2==0).equals(keep)
    f=e[keep].copy();nxt=e.shift(-1).loc[keep]
    closed=f.s==nxt.s
    assert (nxt.event[closed]==3).all()
    f["initial"]=f.event==4
    f["closed"]=closed
    f["end"]=np.where(closed,nxt.t,end).astype(int)
    f["return_close"]=closed&nxt.at_close.eq(True)
    f["return_price"]=np.where(closed,nxt.price,p["close"][end,f.s.to_numpy()])
    f["change"]=f.return_price/f.price-1
    f["delay"]=f.t-(f.due-19)
    f["signal"]=f.due-20
    f["age"]=f.end-f.t+f.return_close.astype(int)
    f["share_ratio"]=f.price/f.return_price
    # Actual sale and repurchase incur two fees. No purchase was made in the
    # initial skip. The final held baseline has the same estimated sale fee.
    rate=.999/1.001
    f["share_ratio"]*=np.where(~f.initial&closed,rate,np.where(f.initial&~closed,1/rate,1.))
    f["value_saved"]=np.where(~f.initial&closed,profit(-1,1+f.change),np.nan)
    f["symbol"]=q.stocks.symbol.to_numpy()[f.s]
    f["start_date"]=q.days[f.t];f["end_date"]=q.days[f.end];f["signal_date"]=q.days[f.signal]
    f["year"]=q.years[f.signal]
    f["score"]=load("history")[f.signal.to_numpy()-q.span("test")[0],f.s.to_numpy(),2]
    assert (f.score<=.100001).all() and (f.delay>=0).all()
    product=f.groupby("s").share_ratio.prod().reindex(d.s,fill_value=1.).to_numpy()
    np.testing.assert_allclose(product,(d.ret+1)/(d.base+1),atol=1.e-10,rtol=1.e-10)
    f.to_parquet(OUT/"cash_intervals.parquet",index=False)
    save(f[f.symbol.isin(["002230.SZ","002290.SZ"])],"focus_intervals")
    ready=f[closed&~f.initial]
    results=[]
    for name,u in [("all",ready),("cohort",ready[ready.s.isin(d[d.cohort].s)]),
                   ("002230.SZ",ready[ready.symbol=="002230.SZ"]),("002290.SZ",ready[ready.symbol=="002290.SZ"]),
                   *[(str(x),g) for x,g in ready.groupby("year")]]:
        k=u.value_saved>0
        results.append(dict(name=name,n=len(u),names=u.s.nunique(),dates=u.signal.nunique(),
            win=k.mean(),avoided=k.sum(),missed=(~k).sum(),price=u.change.mean(),median=u.change.median(),
            net=u.value_saved.mean(),saved=u.value_saved[k].mean(),lost=-u.value_saved[~k].mean(),
            share=np.expm1(np.log(u.share_ratio).mean()),loss10=(u.change>=.10).mean(),
            save10=(u.change<=-.10).mean(),delay=(u.delay>0).mean(),late=(u.end>u.due).mean()))
    df=pd.DataFrame(results);save(df,"cash_review")
    print(df.head(4).round(4).to_string(index=False))
    print("open",int((~closed).sum()),"initial",int(f.initial.sum()),"reconciled",len(d))


if __name__=="__main__":
    q=Study()
    episodes(q)
    if "--episodes" not in sys.argv:re_entry(q)
