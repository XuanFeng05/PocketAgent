"""Time, matched sample, concentration and observable date comparisons."""
from gate_replay import *
from attribution import group_index,weights,confidence
from cash_clock import Book,performance

CUTS=[.70,.75,.775,.80,.825,.85,.90,.95]


def attribution_scope(q,allrows):
    rows=[];inc=[];common=[];panels=[];sens=[]
    day=read("market_daily")
    for p in DATES:
        lo,hi=q.span(p)
        g=allrows[(allrows.period==p)&(allrows.side==1)].copy()
        g["weak80"]=(day.below.to_numpy()[g.signal]>=.80)
        g["dual"]=day.gate.to_numpy()[g.signal]
        for state,d in [("all",g),("original",g[g.source==0]),("extra",g[g.source>0]),("late",g[g.source==2]),
             ("in",g[g.weak80]),("out",g[~g.weak80]),("closed",g[g.status=="closed"]),
             ("both",g[g.dual&g.weak80]),("less",g[g.dual&~g.weak80]),("normal",g[~g.dual&~g.weak80])]:
            if d.empty:continue
            meta=dict(period=p,scope=state)
            for match in ("near","near_tight","dip_out","style","market"):
                use=d[d.distance<=.1].dropna(subset=["near"]) if match=="near_tight" else d.dropna(subset=[match])
                if not len(use):continue
                picker=use["near" if match=="near_tight" else match]
                time_=use.signal.to_numpy()
                for wt in ("trade","date"):
                    w=weights(time_,wt)
                    names=use.net.to_numpy()
                    market=use.market.to_numpy()
                    normal=use.normal.to_numpy()
                    a,b,c,e=[np.average(v,weights=w) for v in (names,market,normal,picker)]
                    impact=names-picker.to_numpy()
                    denom=np.bincount(time_-lo,weights=w,minlength=hi-lo)
                    numer=np.bincount(time_-lo,weights=impact*w,minlength=hi-lo)
                    n=hi-lo;center=np.mean(impact) if wt=="trade" else np.average(impact,weights=w)
                    se=hac(center+n*(numer-center*denom)/denom.sum(),40)
                    assert abs(se["diff"]-center)<1.e-11
                    rows.append(dict(**meta,control=match,weight=wt,n=len(use),coverage=len(use)/len(d),
                           dates=len(np.unique(time_)),net=a,normal=c,timing=b-c,market=b,style=e-b,
                           ref=e,edge=a-e,share_market=b/a if a>0 else np.nan,share_edge=(a-e)/a if a>0 else np.nan,
                           lo=se["lo"],hi=se["hi"],p=se["p"],win=np.average(impact>0,weights=w)))
            r=d.groupby("signal").agg(orders=("s","size"),net=("net","mean"),market=("market","mean"),
                                     chosen=("selection","mean"),cash=("worst","mean"))
            if p=="test":
                for t,v in r.iterrows():
                    panels.append(dict(**meta,t=t,date=q.days[t],below=day.below.iat[t],advance=day.inc.iat[t],
                         dual=day.gate.iat[t],**v.to_dict()))
        for distance in [10,20,40]:
            individual=g.signal.to_numpy()
            clusters=group_index(individual,distance)
            dates=g.groupby("signal")[["net","market","selection"]].mean()
            ep=dates.groupby(group_index(dates.index,distance)).mean()
            for k in np.unique(clusters):
                other=g[clusters!=k];left=g[clusters==k]
                if other.empty:continue
                x0=other[other.weak80].groupby("signal").net.mean()
                x1=other[~other.weak80].groupby("signal").net.mean()
                inc.append(dict(period=p,gap=distance,wave=k,begin=left.date.min(),end=left.date.max(),n=len(left),
                      share=other.market.mean()/other.net.mean() if other.net.mean()>0 else np.nan,
                      mean=other.net.mean(),selection=other.selection.mean(),delta=x0.mean()-x1.mean()))
            sens.append(dict(period=p,gap=distance,episodes=len(ep),net=ep.net.mean(),market=ep.market.mean(),
                share=ep.market.mean()/ep.net.mean(),selection=ep.selection.mean(),market_up=(ep.market>0).sum(),
                positive=(ep.net>0).sum(),outperform=(ep.selection>0).sum()))
        # Separate weak and normal dates within the original discount day.
        for name,d in [("all",g),("original",g[g.source==0]),("extension",g[g.source==2]),
                     ("only_dual",g[g.dual]),("not_dual",g[~g.dual])]:
            if d.empty:continue
            dayseries=d.groupby("signal").net.mean().reindex(np.arange(lo,hi)).to_numpy()
            for subset,dates in [("all_dates",np.flatnonzero(np.isfinite(dayseries))),
                         ("first20",np.array(exposure_dates(np.flatnonzero(np.isfinite(dayseries))),int))]:
                y=np.full_like(dayseries,np.nan);y[dates]=dayseries[dates]
                c=compare(y,day.below.to_numpy()[lo:hi]>=.8)
                common.append(dict(period=p,scope=name,selection=subset,**c))
    for key,z in [("layer_controls",rows),("leave_wave",inc),("composition",common),
                 ("source_dates",panels),("wave_gaps",sens)]:save(pd.DataFrame(z),key)


def compare_caps(q,x,P,m):
    raw=[];exposure=[];br=[]
    signals=definitions(m)
    flags={str(cut):m.below.to_numpy()>=cut for cut in CUTS}
    for p in DATES:
        lo,hi=q.span(p);bk=Book(q,P,x,p)
        # Primary and adjacent threshold checks on identical actual opportunity dates.
        trades=tape(p);dates=trades.groupby("signal").net.mean().reindex(np.arange(lo,hi)).to_numpy()
        legs=load_legs(p)
        array={"always":signals["always"],**flags}
        sim,_,_=summarize(q,x,legs,m,array,p,"switch")
        for cut,gate in array.items():
            st=next(r for r in sim if r["key"]==cut)
            if cut=="always":score={}
            else:score=compare(dates,gate[lo:hi])
            for bound in [1,5]:
                summary,case,nav,twin,risk=bk.apply(gate,5,min_names=bound)
                raw.append(dict(period=p,cut=cut,bound=bound,live=st.get("net",np.nan),live_n=st["n"],
                    win=st.get("win",np.nan),cash_effect=st["contribution"],**score,**summary))
                if cut in ("always","0.8"):
                    br.append(pd.DataFrame(dict(period=p,policy=cut,cap=bound,nav=nav,market=twin,date=q.days[lo:hi],
                             tick=np.arange(lo,hi),active=risk)))
        for bound in [1,5]:
            val,_,path,_,_=bk.apply(signals["always"],5,min_names=bound)
            for k in ("weak80","streak","dual_up","drop","onset","up10"):
                d,_,_,_,_=bk.apply(signals[k],5,min_names=bound)
                fraction=min(1.,d["average_alloc"]/val["average_alloc"])
                # This uses realized average allocated principal and serves only as a diagnostic.
                old=performance(q,p,1.+fraction*(path-1.))
                exposure.append(dict(period=p,bound=bound,key=k,ratio=fraction,
                      gate_annual=d["annual"],cash_annual=old["annual"],gate_dd=d["mdd"],cash_dd=old["mdd"],
                      advantage=d["annual"]-old["annual"]))
        print(p,len(raw),flush=True)
        del bk
    d=pd.DataFrame(raw)
    save(d,"thresholds");save(pd.DataFrame(exposure),"exposure_normalized")
    save(pd.concat(br,ignore_index=True),"wealth_lines")
    print(d.query("period=='test' and bound==5")[["cut","yes","no","live_n","live","annual","mdd","no_buy"]].round(4).to_string(index=False))


if __name__=="__main__":
    q,x=inputs();m=read("market_daily")
    if "--caps-only" not in sys.argv:attribution_scope(q,pd.read_parquet(OUT/"attributed.parquet"))
    compare_caps(q,x,panel(),m)
