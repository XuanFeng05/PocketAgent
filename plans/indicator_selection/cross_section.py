"""Prospective cross-sectional tests, one equal-weight observation per calendar quarter."""
import numpy as np
import pandas as pd

from data import HERE,OUT,RULES,loadpan
from formation import SELECTORS,RANDOM,neutral_order


def bootstrap(values):
    a=np.asarray(values);n=len(a);rng=np.random.default_rng(2290)
    if n<8:return (np.nan,)*3
    starts=rng.integers(0,n,size=(20000,(n+3)//4,1))
    idx=((starts+np.arange(4))%n).reshape(len(starts),-1)[:,:n]
    samples=a[idx].mean(axis=1)
    p=(1+np.sum(np.abs(samples-a.mean())>=abs(a.mean())))/(1+len(samples))
    low,high=np.quantile(samples,[.025,.975])
    return low,high,p


def holm(p):
    v=np.asarray(p);order=np.argsort(v)
    out=np.full(len(v),np.nan);ok=order[np.isfinite(v[order])]
    if len(ok):out[ok]=np.minimum(1,np.maximum.accumulate(v[ok]*np.arange(len(ok),0,-1)))
    return out


def main():
    f=pd.read_parquet(OUT/"features.parquet");r=pd.read_parquet(OUT/"next_quarter.parquet")
    df=f.merge(r,on=["t","j"],validate="one_to_one")
    sy,dates,_=loadpan("all");tie=neutral_order(sy,1);neutral=[neutral_order(sy,i) for i in range(1,11)]
    rows=[];examples=[]
    for t,g in df.groupby("t"):
        ids=g.j.to_numpy()
        permutations=[np.argsort(n[ids])[:20] for n in neutral]
        for rule in RULES:
            y=g[rule].to_numpy();held=g.hold.to_numpy();rel=y-held
            for selector in SELECTORS:
                score=g["past_"+rule if selector=="past_rule" else selector]
                order=np.lexsort((tie[ids],-score.to_numpy()))
                quint=np.array_split(order,5);top,bottom=quint[0],quint[-1]
                top20=order[:20];low20=order[-20:]
                rank_ic=score.rank().corr(g[rule].rank())
                rows.append(dict(signal=g.day.iloc[0],finish=g.finish.iloc[0],complete=bool(g.full_quarter.iloc[0]),
                      pool=len(y),rule=rule,selector=selector,rank_ic=rank_ic,
                      spread=y[top].mean()-y[bottom].mean(),relative_spread=rel[top].mean()-rel[bottom].mean(),
                      top_y=y[top].mean(),bottom_y=y[bottom].mean(),top20=y[top20].mean(),bottom20=y[low20].mean(),
                      pool_y=y.mean(),top20_hold=held[top20].mean(),top20_positive=np.mean(y[top20]>1e-12),
                      matched_random=np.mean([y[perm].mean() for perm in permutations]),
                      top20_over_random=y[top20].mean()-np.mean([y[perm].mean() for perm in permutations]),
                      **{f"q{k+1}":y[v].mean() for k,v in enumerate(quint)}))
                if g.day.iloc[0]>="2025-06" and rule=="long_ma":
                    example=np.flatnonzero(g.symbol.to_numpy()=="002290.SZ")
                    examples.append(dict(signal=g.day.iloc[0],selector=selector,pool=len(y),
                              rank=int(np.flatnonzero(order==example[0])[0]+1) if len(example) else None))
    data=pd.DataFrame(rows)
    data.to_csv(HERE/"quarter_diagnostics.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(examples).to_csv(HERE/"case_ranks.csv",index=False,encoding="utf-8-sig")
    summary=[]
    for label,start,end in [("full_years","2014","2025-12-31"),("early","2014","2021-12-31"),
                             ("main","2022","2025-12-31"),("extension","2026","2026-11-27")]:
        s=data[data.finish.between(start,end)]
        for (rule,selector),group in s.groupby(["rule","selector"]):
            low,high,p=bootstrap(group.spread)
            summary.append(dict(period=label,rule=rule,selector=selector,quarters=len(group),full_quarters=int(group.complete.sum()),
                spread=group.spread.mean(),spread_ci_low=low,spread_ci_high=high,p=p,
                relative_spread=group.relative_spread.mean(),positive_quarters=group.spread.gt(0).sum(),
                rank_ic=group.rank_ic.mean(),top20_net=group.top20.mean(),
                top20_minus_hold=(group.top20-group.top20_hold).mean(),top20_minus_random=group.top20_over_random.mean()))
    out=pd.DataFrame(summary)
    out["holm_p"]=out.groupby("period").p.transform(holm)
    out.to_csv(HERE/"factor_tests.csv",index=False,encoding="utf-8-sig")
    print(out[out.period.eq("full_years")][["rule","selector","spread","rank_ic","top20_minus_random","holm_p"]].round(4).to_string(index=False))


if __name__=="__main__":main()
