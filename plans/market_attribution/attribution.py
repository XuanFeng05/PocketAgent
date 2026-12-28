"""Additive return identities, matched controls, concentration and fixed-window sensitivity."""
from timing_data import *
from benchmarks import market_path

KEYS=["net","market","normal","timing","selection","own_clock","win","market_win","excess_win"]


def weighted_mean(frame,w):
    d=frame[KEYS].to_numpy(dtype=float)
    value=(np.nan_to_num(d)*w[:,None]).sum(axis=0)/(np.isfinite(d)*w[:,None]).sum(0)
    return dict(zip(KEYS,value))


def group_index(times,gap=20):
    a=np.unique(times)
    return np.cumsum(np.r_[0,np.diff(a)>gap])[np.searchsorted(a,times)]


def weights(t,scheme):
    if scheme=="trade":return np.ones(len(t))
    _,key=np.unique(t,return_inverse=True)
    v=1./np.bincount(key)[key]
    if scheme=="date":return v
    if scheme=="wave":
        cluster=group_index(t)
        return v/np.bincount(cluster,weights=v)[cluster]
    raise ValueError(scheme)


def describe(y,scheme):
    times=y.signal.to_numpy()
    w=weights(times,scheme)
    out=weighted_mean(y,w)
    assert abs(out["net"]-out["normal"]-out["timing"]-out["selection"])<1.e-11
    total=out["net"]
    for v in ("market","normal","timing","selection"):
        out[v+"_share"]=out[v]/total if total>1.e-4 else np.nan
    return dict(weight=scheme,n=len(y),dates=len(np.unique(times)),waves=len(np.unique(group_index(times))),**out)


def confidence(q,p,y,s,window,seed=12625,reps=5000):
    lo,hi=q.span(p);n=hi-lo
    t=y.signal.to_numpy()-lo
    w=weights(t,s)
    if window=="wave":
        c=group_index(t);size=c.max()+1
        grid=np.random.default_rng(seed).integers(0,size,size=(reps,size))
        def boot(v):return np.bincount(c,weights=v,minlength=size)[grid].sum(axis=1)
    else:
        k=int(np.ceil(n/window))
        u=np.random.default_rng(seed).integers(0,n-window+1,size=(reps,k))
        b=u+window;b[:,-1]-=k*window-n
        def boot(v):
            a=np.r_[0.,np.bincount(t,weights=v,minlength=n).cumsum()]
            return (a[b]-a[u]).sum(axis=1)
    denom=boot(w);ok=denom>0
    means={m:boot(y[m].to_numpy()*w)[ok]/denom[ok] for m in KEYS[:5]}
    keep=means["net"]>1.e-4
    result=dict(draws=int(ok.sum()),positive=keep.mean())
    for m in KEYS[:5]:
        a,b=np.quantile(means[m],[.025,.975])
        result.update({m+"_lo":a,m+"_hi":b})
    if keep.mean()>.95:
        pct=means["market"][keep]/means["net"][keep]
        result["share_lo"],result["share_hi"]=np.quantile(pct,[.025,.975])
    return result


def stats(q,d):
    rows=[];impact=[];controls=[];ci=[];years=[];waves=[];daily=[]
    for (p,side),all_ in d.groupby(["period","side"]):
        tag=dict(period=p,side=side)
        scope={"priced":all_,"closed":all_[all_.status=="closed"],
               "clean":all_[(all_.status=="closed")&(all_.stuck==0)&(all_.jump==0)&
                        q.stocks.metadata.to_numpy()[all_.s]],
               "original":all_[all_.source==0],"short_add":all_[all_.source==1],"extension":all_[all_.source==2]}
        for name,y in scope.items():
            if y.empty:continue
            for scheme in ["trade","date","wave"]:rows.append(dict(**tag,scope=name,**describe(y,scheme)))
        g=all_.groupby("signal",sort=True)
        days=g[KEYS].mean()
        days["n"]=g.size();days["date"]=q.days[days.index];days["cluster"]=group_index(days.index.to_numpy())
        for year,part in all_.groupby("year"):
            for scheme in ["trade","date"]:years.append(dict(**tag,year=year,**describe(part,scheme)))
        for k,a in days.groupby("cluster"):
            ix=(all_.signal>=a.index.min())&(all_.signal<=a.index.max())
            waves.append(dict(**tag,wave=k,first=a.date.iloc[0],last=a.date.iloc[-1],n=int(a.n.sum()),dates=len(a),
                 net=a.net.mean(),normal=a.normal.mean(),market=a.market.mean(),timing=a.timing.mean(),
                 selection=a.selection.mean(),value=all_.net[ix].mean(),
                 without_net=all_.net[~ix].mean(),without_market=all_.market[~ix].mean(),
                 without_edge=all_.selection[~ix].mean()))
        daily.append(days.reset_index().assign(**tag))
        labels=["market","broad","non_signals","l1","end_quoted","end_free","board","style","style_out","dip",
                "dip_out","near","near_tight","own_clock"]
        all_=all_.copy();all_["near_tight"]=all_.near.where(all_.distance<=.10)
        for label in labels:
            ok=all_[label].notna()
            if label=="own_clock":ok&=(all_.own_days>=20)
            z=all_[ok]
            if not len(z):continue
            for weight in ("trade","date"):
                w=weights(z.signal.to_numpy(),weight)
                ref=np.average(z[label],weights=w)
                signal=np.average(z.net,weights=w)
                controls.append(dict(**tag,weight=weight,control=label,matched=len(z),coverage=ok.mean(),ref=ref,
                      strategy=signal,edge=signal-ref,share=ref/signal if signal>1.e-4 else np.nan,
                      outperform=np.average(z.net>z[label],weights=w)))
        if p in ["test","full","early","late","old"]:
            for scheme in ["trade","date"]:
                for window in [60,120,250,"wave"]:
                    ci.append(dict(**tag,weight=scheme,block=str(window),**confidence(q,p,all_,scheme,window)))
        counts=days.n.to_numpy()
        impact.append(dict(**tag,eff_days=counts.sum()**2/(counts**2).sum(),top5=days.nlargest(5,"n").n.sum()/counts.sum(),
                         max_n=int(counts.max()),most=days.loc[days.n.idxmax(),"date"],
                         below20=(all_.days<20).mean(),late_exit=(all_.days>20).mean(),stale=all_.stale_rate.mean(),
                         quarantine=all_.isolated_rate.mean(),unfilled=all_.unfilled_rate.mean(),median=all_.net.median()))
    for key,a in [("summary",rows),("concentration",impact),("intervals",ci),("controls",controls),
                  ("by_year",years),("waves",waves)]:
        save(pd.DataFrame(a),key)
    return pd.concat(daily,ignore_index=True)


def fixed(q,P,daily,trades,alerts):
    rows=[];samples=[]
    for p in DATES:
        lo,hi=q.span(p)
        for side in SIDES:
            a=trades[(trades.period==p)&(trades.side==side)]
            b=alerts[(alerts.t>=lo)&(alerts.t<hi)&(alerts.side==side)]
            for scope,t,s in [("entries",a.signal.to_numpy(),a.s.to_numpy()),("alerts",b.t.to_numpy(),b.s.to_numpy())]:
                for h in HORIZONS:
                    e=t+1;f=t+h
                    fresh=(f<hi)&((P["flag"][np.minimum(e,q.T-1),s]&(BUY if side==1 else SELL))!=0)
                    z=np.flatnonzero(fresh)
                    keep=P["barrier"][e[z],s[z]]==P["barrier"][f[z],s[z]]
                    z=z[keep]
                    net=profit(side,P["close"][f[z],s[z]]/P["open"][e[z],s[z]])
                    market=daily[f"m_{side}_{h}"].to_numpy()[t[z]]
                    raw=pd.DataFrame(dict(t=t[z],s=s[z],net=net,market=market,edge=net-market))
                    dd=raw.groupby("t",sort=True).agg(n=("net","size"),strategy=("net","mean"),
                                 market=("market","mean"),edge=("edge","mean")).reset_index()
                    yr=q.years[lo:hi-h]
                    benchmark=pd.Series(daily[f"m_{side}_{h}"].to_numpy()[lo:hi-h]).groupby(yr).mean().to_dict()
                    norm=np.array([benchmark[y] for y in q.years[t[z]]])
                    for weight in ["trade","date","wave"]:
                        w=weights(t[z],weight)
                        total=np.average(net,weights=w);m=np.average(market,weights=w);base=np.average(norm,weights=w)
                        rows.append(dict(period=p,side=side,weight=weight,horizon=h,scope=scope,
                               n=len(raw),dates=len(dd),net=total,market=m,normal=base,timing=m-base,selection=total-m,
                               share=m/total if total>1e-4 else np.nan,win=np.average(net>1.e-12,weights=w)))
                    if p in ["full","old"]:samples.append(dd.assign(period=p,scope=scope,side=side,horizon=h))
    save(pd.DataFrame(rows),"fixed")
    save(pd.concat(samples,ignore_index=True),"fixed_days")


def main():
    q=Study();P=panel()
    d=pd.read_parquet(OUT/"attributed.parquet")
    d["win"]=d.net>1.e-12;d["market_win"]=d.market>1.e-12;d["excess_win"]=d.net>d.market
    days=stats(q,d);save(days,"entry_days")
    fixed(q,P,read("market_daily"),d,pd.read_parquet(OUT/"alerts.parquet"))
    print(read("summary").query("scope=='priced' and side==1 and weight=='trade'")[
        "period n dates waves net normal market timing selection market_share".split()].round(5).to_string(index=False))
    print(read("controls").query("period=='test' and side==1 and weight=='trade'")[
        "control matched coverage ref strategy edge share".split()].round(5).to_string(index=False))


if __name__=="__main__":main()
