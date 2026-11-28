"""Cross-sectional prevalence and paired comparisons. Each row represents a separate account."""
import pandas as pd
import numpy as np

from ma60_audit import HERE,OUT,START,END,prices
from run import PERIODS

RULES=["long_ma","dual_ma","macd","short_ma","boll","kdj"]
APP=dict(zip(RULES,[1.0522,.6602,.5436,.4448,-.0893,-.2487]))
EPS=1e-12


def main():
    stats=[];overlap=[];samples={};example=[]
    for period,(begin,end) in PERIODS.items():
        df=pd.read_csv(OUT/f"{period}_stocks.csv")
        assert not df.duplicated(["symbol","rule","mode"]).any()
        assert ((df.sells<=df.buys)&(df.buys<=df.sells+1)&(df.mdd>=0)&(df.mdd<=1+EPS)).all()
        cohort=df[df.at_start.eq(1)].copy();cohort["return"]=cohort.nav-1
        length=(pd.Timestamp(end)-pd.Timestamp(begin)).days/365.2425
        for (rule,mode),g in cohort.groupby(["rule","mode"]):
            r=g["return"];cagr=g.nav**(1/length)-1;pos=r.gt(EPS)
            stats.append(dict(period=period,rule=rule,mode=mode,n=len(g),positive=int(pos.sum()),
                positive_rate=pos.mean(),flat=int(r.abs().le(EPS).sum()),inactive=int(g.buys.eq(0).sum()),
                beat_hold=g.nav.gt(g.hold_nav+EPS).mean(),median=r.median(),q10=r.quantile(.1),q90=r.quantile(.9),
                median_cagr=cagr.median(),median_mdd=g.mdd.median(),doubled=int(r.ge(1).sum()),
                goal=int((cagr.gt(.20)&g.mdd.le(.15)).sum()),median_buys=g.buys.median(),median_sells=g.sells.median(),
                median_exposure=g.exposure.median(),median_hold=g.hold_nav.median()-1,
                hold_positive=g.hold_nav.gt(1+EPS).mean(),median_hold_mdd=g.hold_mdd.median()))
        for mode in sorted(cohort["mode"].unique()):
            g=cohort[cohort["mode"].eq(mode)&cohort.rule.isin(RULES)]
            wide=g.pivot(index="symbol",columns="rule",values="return")[RULES]
            assert not wide.isna().any().any()
            count=wide.gt(EPS).sum(axis=1);best=wide.max(axis=1)
            overlap.append(dict(period=period,mode=mode,n=len(wide),all_positive=int((count==6).sum()),
                at_least_four=int((count>=4).sum()),any_positive=int((count>0).sum()),none_positive=int((count==0).sum()),
                ex_post_best_median=best.median(),best_ge_10522=int((best>=1.0522).sum()),
                long_ma_ge_10522=int((wide.long_ma>=1.0522).sum()),
                long_ma_ge_example=int((wide.long_ma>=wide.at["002290.SZ","long_ma"]-EPS).sum()) if "002290.SZ" in wide.index else None))
            if mode==1:
                samples[period]=wide
                if period=="screen_year":
                    wide.assign(gross_stock_return=g.drop_duplicates("symbol").set_index("symbol").price_return,
                                count_positive=count).to_csv(OUT/"same_year_all_stocks.csv",encoding="utf-8-sig")
        for r in df[df.symbol.eq("002290.SZ")&df["mode"].eq(1)].itertuples():
            example.append(dict(period=period,anchor=r.anchor,at_period_start=bool(r.at_start),rule=r.rule,local=r.nav-1,app=APP.get(r.rule) if period=="screen_year" else None,
                                mdd=r.mdd,exposure=r.exposure,buys=r.buys,sells=r.sells,wins=r.wins,price_return=r.price_return))
    s=pd.DataFrame(stats);joint=pd.DataFrame(overlap)
    s.to_csv(HERE/"market_summary.csv",index=False,encoding="utf-8-sig")
    joint.to_csv(HERE/"joint_positive.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(example).to_csv(HERE/"example_results.csv",index=False,encoding="utf-8-sig")
    train=samples["four_years"];next_period=samples["extension"]
    available=train.index.intersection(next_period.index)
    winners=train.loc[available].idxmax(axis=1);expost=next_period.loc[available].max(axis=1)
    selected=np.array([next_period.at[name,rule] for name,rule in winners.items()])
    alternatives=[("past_best",selected),("later_best_seen_afterward",expost),*[(rule,next_period.loc[available,rule]) for rule in RULES]]
    check=pd.DataFrame([dict(policy=rule,n=len(values),positive_rate=(values>EPS).mean(),median=np.median(values),
                       early_universe=len(train),unavailable_at_later_start=len(train)-len(available)) for rule,values in alternatives])
    check.to_csv(HERE/"prior_winner_check.csv",index=False,encoding="utf-8-sig")
    daily=pd.read_csv(OUT/"screen_year_example.csv").pivot(index="date",columns="rule",values="nav")
    chart=daily[["long_ma","macd"]].copy()-1
    close=prices().close.loc[START:END]
    assert list(chart.index)==close.index.strftime("%Y-%m-%d").tolist()
    chart["stock"]=close.to_numpy()/close.iloc[0]-1
    chart.to_csv(OUT/"chart_points.csv")
    print(s[s.period.eq("screen_year")&s["mode"].eq(1)][["rule","n","positive","positive_rate","beat_hold","median","q90","median_mdd","doubled","goal","median_hold","hold_positive"]].round(4).to_string(index=False))
    print(joint[joint["mode"]==1].round(4).to_string(index=False))
    print(check.round(4).to_string(index=False))


if __name__=="__main__":
    main()
