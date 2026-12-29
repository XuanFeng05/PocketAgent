"""Development sample only. Do not promote top exploratory rows as if they were fresh tests."""
from guard_features import *
from guard_ops import *


def filters(f):
    quiet=(f.vol<1)&(f.n20==20)&~f.recentlock
    trend=(f.lead>0)&(f.x20>0)
    new=f.new60
    light=(f.vol<=2)&~f.recentlock
    fast=(f.r5>.10+1e-10)&f.highday
    liquid=f.liq>=2.e8
    stress=f.below>=.8
    return {
        "all":f.s>=0,"rise":f.r5>.05,"new60":new,"new20":f.new20,"wick60":new&~f.highday,
        "failed":f.through60,"two":f.hold_high,"lock":f.lock,"fresh":f.firstlock,"locked_at_open":f.openlock,
        "streak":f.streak>=2,"fast":fast,"churn":new&(f.vol>3),
        "high_vol":(f.vol>=3)&(f.clv<.5),"no_lock":~f.recentlock,
        "lead":trend,"quiet":quiet,"quiet_high":quiet&(f.break20>=-.05-1.e-10),
        "quiet_break":quiet&(f.break20>1.e-10),
        "low_wick":(f.clv<=.5)&liquid,"hot_wick":(f.clv<=.55)&(f.r5>.05),
        "trend_wick":(f.clv<=.5)&trend,"pullback":(f.r5<-.05-1e-10)&(f.r20<0),
        "names":light&trend,"lead_near":light&trend&(f.break60>-.05),
        "prior":(f.break250>-.1)&(f.n250>=210)&light,
        "squeeze":new&f.quiet,"prior_strong":new&(f.lead>.1)&~f.recentlock,
        "calm_break":new&light,"near":light&(f.break20>=-.05),
        "fresh_low":f.firstlock&(f.r20<.15)&(f.r5<.15),
        "fresh_lead":f.firstlock&trend,"hold":f.hold_high&light,
        "new_wick":new&(f.clv<=.8),"good_base":new&(f.r20<=.15)&(f.r5<.15),
        "open_gap_up":(f.gap>.015)&~f.highday,"opening_red":f.gap<-.02,
        "stress":stress,"stress_light":stress&~f.recentlock,
        "stress_weak":stress&(f.bias<0),"stress_near":stress&(f.break60>-.10),
        "stress_lead":stress&(f.lead>0),
        "mild":(f.r5<=.05)&(f.bias<=.05)&(f.score>.05) if "score" in f else quiet,
        "wick_big":(f.upper>.4)&liquid,"below_avg":(f.bias<=0)&liquid,
        "retest":f.tested&light,"low_vol_high":quiet&(f.break20>=-.05)&(f.lead>0),
        "squeeze_old":f.quiet&light&(f.r5>0)&(f.r5<.05)&(f.lead>0),
    }


def stages(m,b,f):
    yield "skip",b.tape.back.to_numpy()
    for name,h in [("fixed",1),("fixed",2),("fixed",5),("fixed",10),
                   ("red",5),("weak",5),("flat",5),("low",5),("trail",10),("ma5",10),("lock",5),("hold",10)]:
        yield name+str(h),defer(m,b,name,h,anchor=f.top20.to_numpy())


def sweep(m,b,f):
    base=make(m,b,"base")
    d=b.tape
    g=filters(f.assign(score=d.score))
    labels=[];stat=[];runs=[]
    y=pd.read_parquet(OUT/"dev_outcomes.parquet")
    for tag,flag in g.items():
        use=(flag&~d.initial);a=d[use&d.closed]
        metrics=y[use]
        labels.append(dict(group=tag,n=use.sum(),closed=len(a),mean=a.change.mean(),cost=-base.log[a.index].mean(),
                 **metrics.mean().to_dict()))
    save(pd.DataFrame(labels),"development/groups")
    for name,p in stages(m,b,f):
        full=make(m,b,name,p);total=paired_stats(d,base,full)
        for tag,flag in g.items():
            spec=make(m,b,tag,p,mask=flag)
            z=paired_stats(d,base,spec)
            select=flag&~d.initial
            gains=pd.Series(spec.delta[select]).groupby(d.year[select].to_numpy()).mean()
            clock=d.signal.to_numpy()[select]
            dk=pd.Series(spec.delta[select]).groupby(clock).mean()
            stat.append(dict(group=tag,action=name,all_cases=int(select.sum()),
                mean_all=spec.delta[select].mean(),by_day=dk.mean(),p_year=(gains>0).sum(),
                leave_one=gains.drop(gains.idxmax()).mean(),**z))
            for yr,r in gains.items():
                runs.append(dict(group=tag,action=name,year=yr,mean=r))
    a=pd.DataFrame(stat)
    save(a,"development/sweep");save(pd.DataFrame(runs),"development/years")
    shortlist=a[(a.chosen>300)&(a.keep10>=.95)&(a.protection>=.95)&(a.mean_all>0)].sort_values("avg_log",ascending=False)
    print(shortlist[['group','action','chosen','mean_all','by_day','p_year','leave_one','pain_reduction','protection','keep10']].head(14).round(5).to_string(index=False))


def limit_probe(m,b):
    # Optimistic diagnostic only. An opening below the limit is not a fill;
    # require a through-print. Otherwise start retrying on the next morning.
    d=b.tape;sel=~d.initial.to_numpy()&d.closed.to_numpy()
    s=d.s.to_numpy();t=d.signal.to_numpy();p=d.sold.to_numpy()
    O=m.o[p,s];C=m.c[t,s];H=m.high(p,s);A=m.atr(t,s)
    base=make(m,b,'base');wait=defer(m,b,"fixed",1)
    rows=[]
    for z in (-.5,-.25,0,.10,.25,.5,1):
        limit=C+z*A
        u=sel&(p==t+1)&(limit>O)
        for buffer in ([0,.001,.005] if z==0 else [.001]):
            hit=u&(H>limit*(1+buffer));order=np.where(u&~hit,wait,p)
            alt=sale_log(m,b,order,d.back.to_numpy())+np.where(hit,np.log(limit/O),0)
            d0=np.maximum(-base.log[sel],0);d1=np.maximum(-alt[sel],0)
            g=np.maximum(base.log[sel],0);good=np.minimum(g,np.maximum(alt[sel],0))
            rows.append(dict(atr=z,buffer=buffer,limit_orders=u.sum(),crossed=hit.sum(),
                mean=(alt-base.log)[sel].mean(),pain_reduction=1.-d1.sum()/d0.sum(),protection=good.sum()/g.sum()))
    save(pd.DataFrame(rows),"development/limit_probe")


if __name__=="__main__":
    with study_command(OUT):
        m=Market();b=reference(m);f=get_features(b)
        sweep(m,b,f);limit_probe(m,b)
