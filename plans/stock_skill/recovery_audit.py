"""Independent per-stock event clock, with share-count reconciliation and trade study."""
from continuous import *
from standalone import marks


def spaced(dates,spacing=20):
    kept=[];next_ok=-1
    for t in dates:
        if t>=next_ok:
            kept.append(int(t));next_ok=int(t)+spacing
    return kept


def chronological(first,ranks,flags,opens,closes,lo,hi,fee=.001):
    """Use searches on event lists, independent of the vector account state machine."""
    alarms=spaced(np.flatnonzero(ranks[first-1-lo:hi-1-lo]<=.10)+first-1)
    bids=np.flatnonzero((ranks[:-1]>.50)&((flags[lo+1:]&BUY)>0))+lo+1
    asks=np.flatnonzero((flags&SELL)>0)
    last=first;ratio=1.;logged=[]
    for t in alarms:
        initial=t==first-1
        if last>t and not initial:continue
        j=asks.searchsorted(t+1)
        if initial:out=first
        elif j<len(asks) and asks[j]<t+20:out=int(asks[j])
        else:continue
        k=bids.searchsorted(out+1)
        last=int(bids[k]) if k<len(bids) else hi
        closed=last<hi
        price=opens[last] if closed else closes[-1]
        change=price/opens[out]-1
        fee_factor=((1-fee)/(1+fee))**(int(closed)-int(initial))
        shares=opens[out]/price*fee_factor
        ratio*=shares
        logged.append((t,out,last,initial,closed,opens[out],price,change,shares))
    expected=ratio*(closes[-1]/opens[first])*(1-fee)/(1+fee)
    return expected,len(alarms),logged


def recovery(q):
    u=pd.read_parquet(OUT/"reentry_long.parquet",filters=[("rule","=","middle")]).sort_values("s")
    lo,hi=q.span("test");h=load("history");p=panel()
    rec=[];error=[];counts=[]
    for r in u.itertuples():
        s=r.s
        amount,n,events=chronological(r.first,h[:,s,2],p["flag"][:,s],p["open"][:,s],p["close"][:,s],lo,hi)
        assert n==r.signals and sum(not x[3] for x in events)==r.sells
        assert (0 if (len(events) and events[0][3]) else 1)+sum(x[4] for x in events)==r.buys
        error.append(abs(amount-(1+r.ret)))
        counts.append(len(events))
        rec.extend((s,*x) for x in events)
    assert max(error)<1.e-9
    df=pd.DataFrame(rec,columns="s signal sold back initial closed exit_price in_price change share_ratio".split())
    df["span"]=df.back-df.sold
    df["delayed"]=df.sold-df.signal-1
    df["symbol"]=q.stocks.symbol.to_numpy()[df.s]
    df["exit_signal"]=q.days[df.signal];df["exit_date"]=q.days[df.sold]
    df["back_date"]=np.where(df.closed,q.days[np.minimum(df.back,hi-1)],"")
    df["sell_rank"]=h[df.signal-lo,df.s,2]
    df["buy_rank"]=np.where(df.closed,h[df.back-1-lo,df.s,2],np.nan)
    df["gain"]=np.where(df.closed&~df.initial,profit(-1,1+df.change),np.nan)
    df["label_year"]=q.years[df.signal]
    df["cohort"]=df.s.isin(u[u.cohort].s)
    next_labels=[]
    for horizon in HORIZONS:
        forward=np.full(len(df),np.nan);bmark=forward.copy()
        for t,part in df[df.back<=hi-horizon].groupby("back"):
            s=np.flatnonzero(np.isfinite(h[t-1-lo,:,2]))
            _,_,raw,_,_=marks(p,t-1,s,horizon,1)
            loc=np.searchsorted(s,part.s)
            assert np.all(s[loc]==part.s)
            forward[part.index]=raw[loc]
            bmark[part.index]=np.nanmean(raw)
        df["r"+str(horizon)]=forward;df["m"+str(horizon)]=bmark
        for name,use in [("all",np.ones(len(df),bool)),("initial",df.cohort.to_numpy()),("after",~df.cohort.to_numpy())]:
            take=np.isfinite(forward)&use
            f=forward[take];z=bmark[take];t=df.back.to_numpy()[take]-1
            y=profit(1,1+f)
            def mean(v):return np.nanmean(daily(t,v,lo,hi-horizon))
            next_labels.append(dict(group=name,h=horizon,n=len(f),names=df.s[take].nunique(),
                change=mean(f),market=mean(z),net=mean(y),by_trade=y.mean(),win=mean(y>0),loss10=mean(y<=-.10),
                **interval(daily(t,f-z,lo,hi-horizon),2*horizon,horizon==20)))
    f=df[df.gain.notna()]
    group=[]
    for k,t in [("all",f),("initial",f[f.cohort]),("after",f[~f.cohort]),
              ("002230.SZ",f[f.symbol=="002230.SZ"]),("002290.SZ",f[f.symbol=="002290.SZ"]),
              ("<=5",f[f.span<=5]),("6/20",f[f.span.between(6,20)]),("21/60",f[f.span.between(21,60)]),
              (">60",f[f.span>60]),*[(str(x),g) for x,g in f.groupby("label_year")]]:
        g=t.gain>0
        group.append(dict(group=k,n=len(t),days=t.signal.nunique(),names=t.s.nunique(),win=g.mean(),saved=g.sum(),
              lost=(~g).sum(),net=t.gain.mean(),price=t.change.mean(),median=t.change.median(),avg_wait=t.span.mean(),
              median_wait=t.span.median(),long_wait=t.span.quantile(.9),short_wait=(t.span<=5).mean(),over60=(t.span>60).mean(),
              positive=t.gain[g].mean(),negative=t.gain[~g].mean(),share_geo=np.expm1(np.log(t.share_ratio).mean()),
              p10_loss=(t.change>=.1).mean(),p10_saved=(t.change<=-.1).mean()))
    summary=pd.DataFrame(group)
    save(summary,"recovery_cash")
    save(df[df.symbol.isin(["002230.SZ","002290.SZ"])],"focus_recovery")
    forward=pd.DataFrame(next_labels);save(forward,"recovery_entry")
    df.to_parquet(OUT/"recovery_intervals.parquet",index=False)
    dump("reconcile",dict(accounts=len(u),error=float(max(error)),events=len(df),closed=int(df.closed.sum()),
           initial=int(df.initial.sum()),initial_and_open=int((df.initial&~df.closed).sum()),
           pending=int((~df.closed).sum()),n_current=int(u.held.sum())))
    print(obj("reconcile"))
    print(summary.iloc[:5][["group","n","win","net","price","median_wait","long_wait","share_geo"]].round(4).to_string(index=False))
    print(forward[forward.group=="all"][["h","n","net","win","diff","lo","hi"]].round(4).to_string(index=False))


if __name__=="__main__":recovery(Study())
