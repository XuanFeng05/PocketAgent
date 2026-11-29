"""Measure actionable competition, paired trade outcomes and finite-capital returns."""
import numpy as np
import pandas as pd
from events import HERE,OUT,PRIOR,loadpan
from models import FIXED,MODELS
from evaluate import subset

SPANS={"early":("2017","2021-12-31",5),"main":("2022","2025-12-31",4),"extension":("2026","2026-11-27",None),
       "continuous":("2017","2026-11-27",(pd.Timestamp("2026-11-27")-pd.Timestamp("2017-01-01")).days/365.2425)}


def bounds(diff,months,annual=False):
    grouped=pd.DataFrame({"d":np.asarray(diff),"m":np.asarray(months)}).groupby("m").d.agg(["sum","count"])
    table=grouped.reindex(pd.period_range(min(months),max(months),freq="M"),fill_value=0)
    n=len(table);rng=np.random.default_rng(2290)
    sample=(rng.integers(0,n,(5000,(n+2)//3,1))+np.arange(3))%n
    sample=sample.reshape(5000,-1)[:,:n]
    num=table["sum"].to_numpy()[sample].sum(axis=1);den=table["count"].to_numpy()[sample].sum(axis=1)
    avg=num[den>0]/den[den>0]
    return np.quantile(np.expm1(12*avg) if annual else avg,[.025,.975])


def competition(stage,curves,trades,scored,dates):
    tape=pd.read_csv(PRIOR/"sessions.txt",sep=" ",header=None)
    daygroups={t:g for t,g in scored.groupby("t")}
    rows=[];paired=[]
    for name in ["baseline",*MODELS,"tree"]:
        key=name+"/weekly/10";held=set();previous_week=None
        sub=trades[trades.policy==key];book={d:g for d,g in sub.groupby("date")}
        for day in curves.loc[curves.policy==key,"date"]:
            t=dates.get_loc(day);wk=tape.iat[t,3]
            g=book.get(day,sub.iloc[:0]);opened=g[g.side.eq("B")]
            sold=set(g.loc[g.side.eq("S")&~g.reason.eq("intraday"),"symbol"]);held-=sold
            if t in daygroups:
                original=daygroups[t];x=original[~original.symbol.isin(held|sold)]
                ready=len(held)<5 and previous_week!=wk
                real=ready and len(x)>=2
                rows.append(dict(run=stage,model=name,date=day,raw=len(original),eligible=len(x),available=ready,
                                 conflict=real,bought=len(opened),candidates="|".join(x.symbol) if real and name=="baseline" else ""))
                if real and len(opened):
                    expected=x.sort_values([name,"rank"],ascending=[False,True]).iloc[0]
                    assert len(opened)==1 and expected.symbol==opened.symbol.iloc[0]
                    base=x.nsmallest(1,"rank").iloc[0]
                    if name=="baseline":
                        for candidate in [*FIXED,"tree"]:
                            pick=x.sort_values([candidate,"rank"],ascending=[False,True]).iloc[0]
                            paired.append(dict(run=stage,date=day,model=candidate,symbol=pick.symbol,base_symbol=base.symbol,
                                               switched=pick.symbol!=base.symbol,ret=pick.net,base=base.net,
                                               exit=int(pick.exit),base_exit=int(base.exit),mean=x.net.mean(),
                                               last_exit=int(x.exit.max()) if x.net.notna().all() else -1))
            if len(opened):previous_week=wk
            held=(held|set(opened.symbol))-set(g.loc[g.reason.eq("intraday"),"symbol"])
            assert len(held)<=5
    return rows,paired


def main():
    _,dates,_=loadpan("all");scored=pd.read_parquet(OUT/"scored.parquet")
    scored=scored.merge(pd.read_parquet(OUT/"gated.parquet",columns=["t","j","tree"]),on=["t","j"],validate="one_to_one")
    summary=[];years=[];daily=[];choices=[];ci=[];edge=[]
    for stage in ["continuous","main"]:
        df=pd.read_csv(OUT/f"{stage}_curve.csv");logs=pd.read_csv(OUT/f"{stage}_fills.csv")
        a,b=competition(stage,df,logs,scored,dates);daily.extend(a);choices.extend(b)
        spans=["main","extension"] if stage=="main" else ["early","continuous"]
        for key,g in df.groupby("policy"):
            for label in spans:summary.append(dict(period=label,policy=key,**subset(g,*SPANS[label])))
            for year in g.date.str[:4].unique():
                years.append(dict(run=stage,year=year,policy=key,**subset(g,year,year+"-12-31",None if year=="2026" else 1)))
        piv=df.pivot(index="date",columns="policy",values="nav")
        lr=np.log(piv/piv.shift(1).fillna(100000.))
        for label in (["main","extension"] if stage=="main" else ["early"]):
            s,e,_=SPANS[label];part=lr.loc[(lr.index>=s)&(lr.index<=e)]
            mo=part.groupby(pd.to_datetime(part.index).to_period("M")).sum()
            for mod in [*MODELS,"tree","gate_ridge","gate_median"]:
                diff=mo[mod+"/weekly/10"]-mo["baseline/weekly/10"]
                low,high=bounds(diff,mo.index,True)
                ci.append(dict(period=label,model=mod,months=len(mo),annual_relative=np.expm1(12*diff.mean()),
                               low=low,high=high,positive_months=int((diff>1e-12).sum())))
    sx=pd.DataFrame(summary);sx.to_csv(HERE/"account_results.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(years).to_csv(HERE/"annual_results.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(ci).to_csv(HERE/"account_uncertainty.csv",index=False,encoding="utf-8-sig")
    opp=pd.DataFrame(daily);opp.to_parquet(OUT/"availability.parquet",index=False)
    pairs=pd.DataFrame(choices);pairs.to_parquet(OUT/"paired_choices.parquet",index=False)
    coverage=[]
    for label,(s,e,length) in SPANS.items():
        stage="main" if label in ("main","extension") else "continuous"
        oo=opp[(opp.run==stage)&opp.date.between(s,e)]
        for name,g in oo.groupby("model"):
            coverage.append(dict(period=label,model=name,signal_days=len(g),raw_competitions=int((g.raw>=2).sum()),
                    actionable=int(g.conflict.sum()),actionable_filled=int(g[g.conflict].bought.sum()),all_buys=int(g.bought.sum())))
        pp=pairs[(pairs.run==stage)&pairs.date.between(s,e)]
        last=dates.searchsorted(pd.Timestamp(e),side="right")-1
        for mod,g in pp.groupby("model"):
            mature=g[(g.exit>=0)&(g.base_exit>=0)&(g.exit<=last)&(g.base_exit<=last)]
            diff=mature.ret-mature.base
            low,high=bounds(diff,pd.to_datetime(mature.date).dt.to_period("M")) if len(diff) else (np.nan,np.nan)
            complete=mature[(mature.last_exit>=0)&(mature.last_exit<=last)]
            edge.append(dict(period=label,model=mod,days=len(g),switched=int(g.switched.sum()),mature_pairs=len(mature),
              mean_gain=diff.mean(),low=low,high=high,improved=int((diff>1e-10).sum()),worse=int((diff< -1e-10).sum()),
              complete_choice_sets=len(complete),mean_over_candidate_average=(complete.ret-complete["mean"]).mean()))
    pd.DataFrame(coverage).to_csv(HERE/"opportunities.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(edge).to_csv(HERE/"paired_returns.csv",index=False,encoding="utf-8-sig")
    print(sx[sx.policy.isin([k+"/weekly/10" for k in ["baseline",*MODELS,"hindsight"]])][["period","policy","cagr","total","mdd","buys"]].round(4).to_string(index=False))
    print(pd.DataFrame(coverage).query('model=="baseline"').to_string(index=False))


if __name__=="__main__":main()
