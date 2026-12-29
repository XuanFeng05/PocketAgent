"""Follow-up diagnostic restricted to original 60-day breakouts. Not in the initial hypothesis family."""
from guard_accounts import *
from guard_features import get_features
from confirmation import evaluate
from stale import checkpoints


def check_group(m,b):
    f=get_features(b);d=b.tape;s=d.s.to_numpy();t=d.sold.to_numpy()
    base=make(m,b,"base");u=d.back.to_numpy()
    mask=f.new60.to_numpy()&~d.initial.to_numpy()
    severe=advance(m,b,"severe")
    t0=np.minimum(severe-1,b.hi-1)
    before=m.c[t0,s]
    above=before>=d.exit_price.to_numpy()
    idx=m.index[t0]/m.index[np.maximum(t-1,b.lo)]
    strong=(before/d.exit_price.to_numpy())>=idx
    high=f.highday.to_numpy()&(f.r5.to_numpy()>.10+1.e-10)
    a=severe<u
    # Diagnostic conditions are evaluated at the first qualifying breadth day.
    # The original trigger and sale sample are the same for all variants.
    plans={"market_all":a,"market_profit":a&~above,"market_above":a&above,
           "market_relative":a&strong,"market_under":a&~strong,"market_sprint":a&high}
    choices={k:make(m,b,k,back=severe,mask=v&mask,action="restore") for k,v in plans.items()}
    x,_=checkpoints(m,b)
    for what in ["steady20","steady_repeat","soft20","green20","extended20","lower20"]:
        choices[what]=make(m,b,what,back=x[what],mask=mask&(x[what]<u),action="restore")
    close,free=closing_orders(m,b)
    for what,gate in [("close_wick",f.clv<.8),("close_mid",f.clv<.5),("close_lower_volume",(f.vol>=3)&(f.clv<.5)),
                      ("close_notop",~f.highday),("close_fast",high),("close_open_gap",f.gap>.015)]:
        choices[what]=make(m,b,what,close,mask=gate&mask,action="close",close=free)
    out=[];ref,_=replay(m,b,base)
    for name,p in choices.items():
        part=paired_stats(d,base,p,mask=mask);all_=paired_stats(d,base,p)
        if not part["chosen"]:continue
        sub=paired_stats(d,base,p,mask=mask&p.chosen)
        r,_=replay(m,b,p)
        v=stats(ref[b.cohort],r[b.cohort],"initial")
        clk=np.where(p.back<u,p.back-1,d.signal.to_numpy())[p.chosen]
        gain=pd.Series(p.delta[p.chosen]).groupby(clk).sum()
        out.append(dict(sample=b.period,rule=name,n=part["n"],chosen=part["chosen"],n_days=clk.size if not len(clk) else len(gain),
             cohort=v["n"],annual=v["annual"],annual_gap=v["annual_gap"],dd=v["dd"],dd_base=v["base_dd"],
             full_mean=p.delta[p.chosen].mean(),total=p.delta[p.chosen].sum(),
             without_best=gain.sum()-gain.max(),beat=(p.delta[p.chosen]>1.e-10).mean(),changed_gain=part["chosen_log"],
             was20=part["up20_before"],now20=part["up20"],was50=part["up50_before"],now50=part["up50"],
             loss_reduction=part["pain_reduction"],protection=part["protection"],keep10=part["keep10"],
             count_lost=part["down10_lost"],conditional=sub["protection"],overall=all_["protection"]))
    return pd.DataFrame(out)


def pressure(m,b):
    d=b.tape;z=get_features(b)
    a=pd.read_parquet(OUT/(b.period+"_outcomes.parquet"))
    core=z.new60&~d.initial
    states={"top":core,"sprint":core&z.highday&(z.r5>.10+1.e-10),"soft":core&~z.highday,
       "locked":core&z.lock,"light_lock":core&z.lock&(z.vol<1),
       "heavy_lock":core&z.lock&(z.vol>=1),"low_no_lock":core&~z.lock&(z.vol<1),
       "only_quiet":core&~z.recentlock&(z.vol<1),"new_20_quiet":(z.vol<1)&~z.recentlock&
              (z.n20==20)&(z.break20>1.e-10)&~d.initial}
    out=[]
    for name,mk in states.items():
        w=a[mk];g=d[mk&d.closed]
        out.append(dict(period=b.period,feature=name,n=mk.sum(),mature=w.run60.notna().sum(),
            completed=len(g),f20=w.f20.mean(),f60=w.f60.mean(),u20=(w.f20.dropna()>0).mean(),
            up_first=w.run60.mean(),down_first=w.fail60.mean(),
            fly=(g.change>=.20-1.e-10).mean(),fall=(g.change<=-.1+1.e-10).mean(),
            pricemove=g.change.mean(),win=(g.change<.999/1.001-1).mean(),
            ret_close=w.f1.mean(),ret_open=w.o1.mean()))
    return pd.DataFrame(out)


def profile(m):
    d=pd.read_parquet(OUT/"full_base.parquet");f=pd.read_parquet(OUT/"full_features.parquet")
    w=pd.read_parquet(OUT/"tails.parquet",filters=[("rule","=","base")]).set_index("idx")
    metrics=[]
    for threshold in (.10,.20,.50,1.):
        sub=d[d.closed&~d.initial&(d.change>=threshold-1.e-10)]
        for tag,g in [("all",sub),("break60",sub[f.new60[sub.index]])]:
            s=g.s.to_numpy();t=g.sold.to_numpy();u=g.back.to_numpy()
            price=g.exit_price.to_numpy()
            hit=u.copy()
            lo=w.loc[g.index,"dip"].to_numpy()
            for k in range(int((u-t).max())):
                active=(hit==u)&(t+k<u)
                if not active.any():break
                i=np.flatnonzero(active);day=t[i]+k
                cut=i[m.valid(day,s[i])&(m.c[day,s[i]]/price[i]>=1+threshold-1.e-10)]
                hit[cut]=t[cut]+k
            lag=hit-t+1
            metrics.append(dict(criterion=threshold,group=tag,n=len(s),median_wait=np.median(u-t),
                over60=np.mean(u-t>60),met_first5=np.mean(lag<=5),met_first20=np.mean(lag<=20),
                met_first60=np.mean(lag<=60),below5=np.mean(lo<=-.05+1.e-10),
                below10=np.mean(lo<=-.10+1.e-10),median_first=np.median(lag)))
    save(pd.DataFrame(metrics),"tail_timing")


if __name__=="__main__":
    with study_command(OUT):
        m=Market();groups=[];rows=[]
        for part in ("dev","early","late","full"):
            b=reference(m,part)
            groups.append(pressure(m,b));rows.append(check_group(m,b));print(part,flush=True)
        save(pd.concat(groups,ignore_index=True),"breakout_groups")
        save(pd.concat(rows,ignore_index=True),"breakout_timing")
        profile(m)
