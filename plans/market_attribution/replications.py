"""Stress checks for stock count, yearly omission, depth conditioning and exit composition."""
from sample_five import *
from market_gates import exposure_dates

def sample(q,x):
    P=panel()
    states=definitions(read("market_daily"));rows=[];controls=[]
    for p in ["test","early","late","full","middle","old"]:
        for key in ["always","weak80"]:
            for gap in [1,4]:
                r,y,dd=simulate(q,P,x,p,states[key],False,gap=gap)
                rows.append(dict(period=p,policy=key,gap=gap,**r))
                if gap==1:
                    first=(y,dd)
                else:
                    controls.append(dict(period=p,policy=key,ret_better=(y>first[0]).mean(),
                        lower_dd=(dd<first[1]).mean(),both=((dd<first[1])&(y>first[0])).mean(),
                        annual_diff=np.median(y-first[0]),dd_diff=np.median(dd-first[1])))
        print("sampling",p,flush=True)
    a=pd.DataFrame(rows)
    check=read("sample5").query("universe=='selected'")
    joint=a.query("gap==1").merge(check,on=["period","policy"])
    for key in ["annual_p50","dd_p50","annual_p05","annual_p95"]:
        np.testing.assert_allclose(joint[key+"_x"],joint[key+"_y"],atol=1e-12)
    save(a,"pace_random");save(pd.DataFrame(controls),"pace_random_pairs")
    print(a.query("period=='test' and policy=='weak80'")[["gap","annual_p05","annual_p50","annual_p95",
               "dd_p05","dd_p50","dd_p95","over15"]].round(4).to_string(index=False))


def time_check(q):
    d=pd.read_parquet(OUT/"pace_paths.parquet")
    rows=[]
    for (p,key,bound,m),g in d[d.method.isin(["none","gap4"])].groupby(["period","key","bound","method"]):
        g=g.sort_values("t")
        nav=g.nav.to_numpy()
        years=q.years[g.t.to_numpy()]
        r=np.diff(np.log(nav),prepend=0.)
        for year in np.unique(years):
            focus=years!=year
            omit=np.exp(np.cumsum(r[focus]))
            x,_,_=drawdown(np.r_[1.,omit])
            duration=(len(omit)/len(nav))*(pd.Timestamp(g.date.iloc[-1])-pd.Timestamp(g.date.iloc[0])).days/365.2425
            rows.append(dict(period=p,key=key,bound=bound,method=m,skip=year,
                 annual=omit[-1]**(1./duration)-1,mdd=x,remaining_days=len(omit)))
    save(pd.DataFrame(rows),"skip_year")


def tier(q):
    all_=pd.read_parquet(OUT/"attributed.parquet")
    m=read("market_daily")
    rows=[];compact=[]
    for p in DATES:
        x=all_[(all_.period==p)&(all_.side==1)].copy()
        x["b80"]=m.below.to_numpy()[x.signal]>=.8
        x["recover"]=m.inc.diff().to_numpy()[x.signal]>0
        x["dual"]=m.gate.to_numpy()[x.signal]
        x["gap"]=x.net-x.near
        x["mae10"]=x.worst<=-.1
        x["mae20"]=x.worst<=-.2
        x["pwin"]=x.net>1e-12
        for variant,z in [("all",x),("closed",x[x.status=="closed"]),("dual",x[x.dual]),("original",x[x.source==0]),
            ("extension",x[x.source==2]),("recover",x[x.recover]),("falling",x[~x.recover])]:
            for flag,a in z.groupby("b80"):
                d=a.groupby("signal")[["market","net","selection","near","gap","pwin","mae20"]].mean()
                rows.append(dict(period=p,subset=variant,above=flag,n=len(a),dates=len(d),net=a.net.mean(),
                       win=a.pwin.mean(),market=a.market.mean(),edge=a.selection.mean(),
                       dip=a.near.mean(),tail=a.net.quantile(.05),date_net=d.net.mean(),date_market=d.market.mean(),
                       date_edge=d.selection.mean(),date_bias=d.near.mean(),date_dip_gap=d.gap.mean(),
                       date_win=d.pwin.mean(),positive_days=(d.net>0).mean(),mae20=a.mae20.mean(),
                       date_risk=d.mae20.mean(),first20=len(exposure_dates(d.index.to_numpy()))))
        for kind,frame in [("all",x),("no_2024",x[x.year!=2024]),("no_2026",x[x.year!=2026]),
                   ("baseline_length",x[(x.days==20)&(x.status=="closed")]),
                   ("no_locks",x[(x.stuck==0)&(x.jump==0)&(x.status=="closed")])]:
            if frame.empty:continue
            dates=frame.groupby("signal").net.mean()
            flags=m.below.to_numpy()[dates.index]>=.80
            delta=dates[flags].mean()-dates[~flags].mean()
            compact.append(dict(period=p,subset=kind,n=len(frame),dates=len(dates),
                  diff=delta,total=frame.net.mean(),market=frame.market.mean(),selection=frame.selection.mean(),
                  share=frame.market.mean()/frame.net.mean() if frame.net.mean()>1e-5 else np.nan))
    save(pd.DataFrame(rows),"entry_table");save(pd.DataFrame(compact),"sanity")
    print(pd.DataFrame(rows).query("period=='test' and subset in ['all','dual']")[
          "subset above n dates net market date_net date_market date_edge positive_days mae20".split()].round(5).to_string(index=False))


if __name__=="__main__":
    q,x=inputs();time_check(q);tier(q);sample(q,x)
