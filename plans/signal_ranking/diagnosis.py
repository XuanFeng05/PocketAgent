"""Attribution, stability of predictors, economic sensitivity and prospective frozen state."""
import numpy as np
import pandas as pd

from events import HERE,OUT,PRIOR,FEATURES,loadpan,dump,sha
from models import MODELS,fit
from assess import SPANS


def main():
    names,dates,_=loadpan("all");all_events=pd.read_parquet(OUT/"events.parquet")
    x=pd.read_parquet(OUT/"gated.parquet")
    rows=[]
    for year in range(2017,2027):
        cutoff=dates.searchsorted(f"{year}-01-01")
        samples=all_events[(all_events["rank"]<=20)&all_events.exit.between(0,cutoff-1)&(all_events.t<cutoff)]
        beta,mu,sd=fit(samples,False);w=1/samples.groupby("t").t.transform("size")
        alpha=np.average(samples.net,weights=w)
        train=(samples[FEATURES].to_numpy()-mu)/sd@beta+alpha
        g=x[x.year.eq(year)].copy()
        g["forecast"]=(g[FEATURES].to_numpy()-mu)/sd@beta+alpha
        assert (g.forecast.gt(0)==g.gate_ridge).all()
        # Out-of-time descriptive discrimination at a median determined entirely by prior data.
        g["upper_half"]=g.forecast>=np.median(train)
        g["forecast_positive"]=g.forecast>0
        for r in g.itertuples():
            rows.append(dict(date=r.date,t=r.t,symbol=r.symbol,year=year,exit=r.exit,net=r.net,score=r.forecast,
                             positive=r.forecast_positive,upper=r.upper_half))
    predictions=pd.DataFrame(rows);out=[]
    for period,(a,b,_) in SPANS.items():
        raw=predictions[predictions.date.between(a,b)]
        last=dates.searchsorted(pd.Timestamp(b),side="right")-1;known=raw[raw.exit.between(0,last)]
        for k,g in [("all",known),("predicted_positive",known[known.positive]),("predicted_nonpositive",known[~known.positive]),
                    ("above_train_median",known[known.upper]),("below_train_median",known[~known.upper])]:
            out.append(dict(period=period,group=k,n=len(g),out_of=len(raw),forecast=g.score.mean(),realized=g.net.mean(),
                     win=g.net.gt(0).mean(),median=g.net.median(),positive_forecast_fraction=raw.positive.mean()))
    pd.DataFrame(out).to_csv(HERE/"calibration.csv",index=False,encoding="utf-8-sig")
    a=pd.read_parquet(OUT/"attribution.parquet")
    tab=a.pivot(index="symbol",columns="policy",values="contribution").fillna(0)
    scores=[]
    for policy in ["ridge20","ridge100","pooled20","tree","gate_ridge"]:
        d=tab[policy+"/weekly/10"]-tab["baseline/weekly/10"]
        scores.append(dict(model=policy,net_difference=d.sum(),top3=d.nlargest(3).sum(),bottom3=d.nsmallest(3).sum(),
                           difference_without_best3=d.sum()-d.nlargest(3).sum(),difference_without_worst3=d.sum()-d.nsmallest(3).sum(),
                           largest_gain=d.idxmax(),largest_loss=d.idxmin()))
    pd.DataFrame(scores).to_csv(HERE/"attribution_summary.csv",index=False,encoding="utf-8-sig")
    # Freeze a paper comparison for genuinely later quotes, without predicting or fabricating future data.
    current=all_events[(all_events["rank"]<=20)&all_events.exit.between(0,len(dates)-1)]
    beta,mu,sd=fit(current,True)
    dump(HERE/"forward_freeze.json",dict(as_of=str(dates[-1].date()),first_eligible="after 2026-11-27 close",
          primary="existing low-volatility rank / weekly MACD / 5% initial-cost stop",
          shadow_only="frozen linear rank; maintain separate account on future data",
          features=FEATURES,coef=beta.tolist(),scale=sd.tolist(),mean=mu.tolist(),closed_events=len(current),
          comparison="same top 20, fresh MACD crosses, 5 positions, one new buy per week, both accounts start cash, same 10bps per side",
          checkpoint="first 30 actionable conflicts or 12 months: record counts, compare paired closed outcomes, equity and drawdown; mark unresolved labels",
          dated_input=sha(OUT/"events.parquet")))
    print(pd.DataFrame(out).query("period=='main'").round(4).to_string(index=False))
    print(pd.DataFrame(scores).round(4).to_string(index=False))


if __name__=="__main__":main()
