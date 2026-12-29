"""Friction, breadth ties, adjacent thresholds, execution failure and concentration diagnostics."""
from evaluate_guard import *


def checks(m):
    rows=[];pairs=[]
    for period in ("full","late","early"):
        for case,fee,slip,strict,delay in [
             ("default",.001,0.,False,0),("fees",.003,0.,False,0),
             ("slip10",.001,.001,False,0),("slip30",.001,.003,False,0),("slip50",.001,.005,False,0),
             ("strict5",.001,0.,True,0),("lag",.001,0.,False,1),("locked10",.001,0.,False,0),
             ("next_open",.001,0.,False,0)]:
            b=reference(m,period,delay=delay,strict=strict)
            f=features(m,b) if strict or delay else get_features(b)
            failed=None
            if case=="locked10":failed=np.random.default_rng(41128).random(len(f))<.10
            if case=="next_open":failed=np.ones(len(f),bool)
            z=analysis(m,b,f,["base","close_vol","weak10","twin","severe","triple","close_weak"],fee=fee,
                        slip=slip,close_fails=failed,boots=0)
            x=z["summary"].query("group=='initial'").merge(z["paired"],on=["period","rule"])
            rows.append(x.assign(case=case))
            print(period,case,flush=True)
        b=reference(m,period);f=get_features(b)
        for k in (2,3,4):
            for pos in (.40,.50,.60):
                gate=(f.vol>=k)&(f.clv<pos)
                z=analysis(m,b,f,["base","close_vol"],variants={"high_vol":gate},boots=0)
                v=z["summary"].query("group=='initial' and rule=='close_vol'").merge(z["paired"],on=["period","rule"])
                pairs.append(v.assign(vol=k,clv=pos))
    a=pd.concat(rows,ignore_index=True)
    save(a,"sensitivity")
    save(pd.concat(pairs,ignore_index=True),"nearby")
    print(a.query("period=='late' and rule=='close_vol'")[["case","annual","selected_avg","pain_reduction","protection","keep10"]].round(5).to_string(index=False))


def tail_costs(m):
    """Missed upside and downside experienced while out. Open vs close boundaries respect order timing."""
    b=reference(m,"full");f=get_features(b);d=b.tape
    rec=[];tail=[]
    for p in offers(m,b,f,["base","twin","weak10","close_vol","close_weak","severe","triple","skip60","quiet5"]):
        ids=np.flatnonzero(~d.initial.to_numpy()&d.closed.to_numpy())
        stock=d.s.to_numpy()[ids]
        # Price at which the account left. Ignore a closing day prior to a closing sale.
        start=p.out[ids];stop=p.back[ids]
        empty=start>=stop
        px=np.where(p.at_close[ids],m.c[start,stock],m.o[start,stock])
        z=stop-start-p.at_close[ids].astype(int)
        k=np.repeat(np.arange(len(z)),z)
        age=np.arange(len(k))-np.repeat(np.cumsum(z)-z,z)
        dates=start[k]+p.at_close[ids][k]+age
        ok=m.valid(dates,stock[k])
        vals=m.c[dates,stock[k]]/px[k]-1
        peaks=np.maximum(p.change[ids],0.);worst=np.minimum(p.change[ids],0.)
        np.maximum.at(peaks,k[ok],vals[ok]);np.minimum.at(worst,k[ok],vals[ok])
        if p.name=="base": origpeak,origworst=peaks,worst
        for label,active in [("all",np.ones(len(ids),bool)),("changed",p.chosen[ids])]:
            if not active.any():continue
            a=peaks[active];low=worst[active];b0=origpeak[active];b1=origworst[active]
            rec.append(dict(rule=p.name,part=label,n=active.sum(),peak=a.mean(),dip=low.mean(),before_peak=b0.mean(),before_dip=b1.mean(),
               peak20=(a>=.20-1.e-10).sum(),was20=(b0>=.20-1.e-10).sum(),
               peak50=(a>=.50-1.e-10).sum(),was50=(b0>=.50-1.e-10).sum(),
               dip10=(low<=-.10+1.e-10).sum(),was10=(b1<=-.1+1.e-10).sum(),
               peak90=np.quantile(a,.90),peak99=np.quantile(a,.99)))
        if p.name in ("base","twin","close_vol","severe"):
            tail.append(pd.DataFrame(dict(rule=p.name,idx=ids,peak=peaks,dip=worst)))
    save(pd.DataFrame(rec),"excursions")
    pd.concat(tail,ignore_index=True).to_parquet(OUT/"tails.parquet",index=False)


if __name__=="__main__":
    with study_command(OUT):
        m=Market()
        if "--tail" in sys.argv:tail_costs(m)
        else:checks(m)
