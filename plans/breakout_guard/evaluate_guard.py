"""Evaluate the frozen candidates before opening any new exploratory branches."""
from policies import *
from confirmation import evaluate as confirm_eval
from auction import compare as auction_table
from event_model import diagnosis

PRIMARY=["close_vol","weak10","quiet5","twin","severe","triple"]
EVALUATE=["base",*PRIMARY,"always1","always5","skip60","skipfast","skipquiet","close_all",
          "light5","market10","weaken","close_weak","close_both","close_wide","close_wick","close_high",
          "thaw","blend","tri","storm","quietblend"]
REPORT=["base","twin","close_vol","weak10","severe","quiet5","triple","close_weak","skip60","skipfast","skipquiet","thaw"]


def events(m,b,f,y):
    groups=filters(f.assign(score=b.tape.score))
    groups.update({"volClose":(f.vol>=3)&(f.clv<.5),
            "rising60":f.new60 & (f.r5>.05+1.e-10),
            "rising_quiet":groups["quiet_break"]&(f.r5>.05+1.e-10),
            "rising_lock":groups["fast"]&f.new60,
            "rising_wick":f.new60&(f.clv<.5),
            "calm_break20":(f.break20>1.e-10)&(f.n20==20)&(f.vol<2)&~f.recentlock,
            "heated20":(f.break20>1.e-10)&(f.n20==20)&(f.r5>.1+1.e-10)&f.highday,
            "break20close":(f.break20>1.e-10)&(f.n20==20),
            "break20big":(f.break20>1.e-10)&(f.n20==20)&(f.vol>=3),
            "break20unlocked":(f.break20>1.e-10)&(f.n20==20)&~f.recentlock,
            "no_new":f.break20<=1.e-10,
            "new60low":f.new60&(f.vol<1)&~f.recentlock,
            "new60run":f.new60&(f.r5>.1+1.e-10)&f.highday,
            "locked":f.lock,"repeat":f.lock&f.priorlock,
            "surge3":(f.r5>.05+1.e-10)&(f.vol>=3)&(f.clv<.5)})
    d=b.tape;metrics=[]
    for group,a in groups.items():
        loc=a&~d.initial
        complete=loc&d.closed;known=y.loc[loc]
        mature=known[known.run60.notna()]
        v=d.loc[complete]
        group_cost=np.log(v.exit_price.to_numpy()/v.in_price.to_numpy()*.999/1.001)
        metrics.append(dict(period=b.period,group=group,alerts=int(loc.sum()),stocks=d.s[loc].nunique(),dates=d.signal[loc].nunique(),
                 priced_60=len(mature),up_first=int(mature.run60.sum()),down_first=int(mature.fail60.sum()),
                 walk=int((mature.fail60+mature.run60==0).sum()),up60=mature.run60.mean(),down60=mature.fail60.mean(),
                 f1=known.f1.mean(),o1=known.o1.mean(),f5=known.f5.mean(),f20=known.f20.mean(),f60=known.f60.mean(),
                 win20=(known.f20.dropna()>1.e-10).mean(),win60=(known.f60.dropna()>1.e-10).mean(),
                 n20=known.f20.notna().sum(),n60=known.f60.notna().sum(),hold60=(known.f60.dropna()>=.1-1e-10).mean(),
                 closed=len(v),pending=int((loc&~d.closed).sum()),positive=(group_cost>0).mean(),avg_log=group_cost.mean(),
                 mean=v.change.mean(),med=v.change.median(),up20=(v.change>=.2-1.e-10).mean(),down10=(v.change<=-.1+1.e-10).mean(),
                 above20=(v.change>=.2-1.e-10).sum(),below10=(v.change<=-.1+1.e-10).sum()))
    return pd.DataFrame(metrics)


def check(period):
    m=Market();b=reference(m,period);f=get_features(b)
    y=pd.read_parquet(OUT/(period+"_outcomes.parquet"))
    (OUT/period).mkdir(exist_ok=True)
    save(events(m,b,f,y),period+"/groups")
    save(confirm_eval(m,b,f),period+"/confirmation")
    z,r=auction_table(m,b,f)
    save(z,period+"/auction");save(r,period+"/auction_year")
    if period in ("dev","late","early"):
        _,table=diagnosis(m,b,f,y)
    print("groups",period,flush=True)
    a=analysis(m,b,f,EVALUATE,trace=period=="full",save_tape=period=="full",boots=5000)
    persist(a,period)
    summary=a["summary"].query("group=='initial'").merge(a["paired"],on=["period","rule"])
    save(summary,period+"/review")
    primary=a["matching"].query("control=='trade' and rule in @PRIMARY").copy()
    assert len(primary)==len(PRIMARY)
    primary["p_holm"]=holm(primary.p.fillna(1).to_numpy())
    save(primary,period+"/family")
    print(summary.loc[summary.rule.isin(REPORT),["period","rule","annual","annual_gap","dd","beat","lose","pain_reduction","protection","keep10"]].round(5).to_string(index=False),flush=True)


def annual():
    m=Market();rows=[];events=[]
    for yr in range(2014,2027):
        b=reference(m,yr);f=features(m,b)
        result=analysis(m,b,f,REPORT,boots=0)
        a=result["summary"].query("group=='initial'").copy();a["year"]=yr
        rows.append(a)
        s=result["paired"].copy();s["year"]=yr
        events.append(s)
        print(yr,len(b.s),len(b.tape),flush=True)
    annual=pd.concat(rows,ignore_index=True);save(annual,"yearly")
    save(pd.concat(events,ignore_index=True),"yearly_trades")
    old=pd.read_csv(PRIOR/"risk_years.csv").query("rule=='middle'").sort_values("year")
    new=annual[annual.rule=="base"].sort_values("year")
    np.testing.assert_allclose(old.ret,new.ret,atol=2.e-10)
    np.testing.assert_allclose(old.draw,new.avg_dd,atol=2.e-10)
    rows=[]
    for name,use in [("dev",annual.year.between(2019,2023)),("early",annual.year<2019),
                   ("late",annual.year>=2024),("all",annual.year>0),("since19",annual.year>=2019)]:
        for rule,d in annual[use].groupby("rule"):
            x=d.mean_edge.to_numpy()
            rows.append(dict(period=name,rule=rule,n=d.n.sum(),years=len(d),before=d.base_return.mean(),
                ret=d.ret.mean(),diff=x.mean(),base_draw=(d.avg_dd-d.draw_gap).mean(),draw=d.avg_dd.mean(),
                draw_gap=d.draw_gap.mean(),drop_best=(x.sum()-x.max())/(len(x)-1),worst=x.min(),
                best=x.max(),wins=(x>1.e-10).sum(),lose=(x< -1.e-10).sum(),active=d.invest.mean()))
    save(pd.DataFrame(rows),"yearly_summary")
    print("matched all 13 prior year results")


if __name__=="__main__":
    with study_command(OUT):
        for period in sys.argv[1:] or ["dev","late","early","full","annual"]:
            if period=="annual":annual()
            else:check(period)
