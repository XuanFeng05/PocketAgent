"""Test whether stocks that later double were identifiable at the previous formation date."""
import subprocess
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from data import HERE,J,OUT,R,RULES,loadpan,sha
from formation import SELECTORS,RANDOM,schedules


def main():
    sy,dates,_=loadpan("all");lookup={s:i for i,s in enumerate(sy)};ranks=schedules(sy)
    latest=J/"stock_indicator_replay"
    cases=[]
    for yr in range(2014,2027):
        t=dates.searchsorted(f"{yr}-01-01")-1
        h=min(len(dates)-1,dates.searchsorted(f"{yr+1}-01-01")-1)
        cases.append((str(yr),t,t,h))
    t=dates.get_loc("2025-11-28")
    cases.append(("screenshot",max(x for x in ranks if x<t),t,len(dates)-1))
    def run(case):
        label,form,start,end=case
        date=str(dates[start].date());terminal=str(dates[end].date())
        prefix=OUT/("annual_stock_"+label);path=OUT/(prefix.name+"_stocks.csv")
        subprocess.run([str(R/"runtime_layer/tmp/selection_stock.exe"),str(J/"all"),date,terminal,str(prefix),"002290.SZ"],check=True)
        if label in ("screenshot","2026"):
            previous="screen_year" if label=="screenshot" else "extension"
            assert sha(path)==sha(latest/f"{previous}_stocks.csv"),label
        df=pd.read_csv(path);df=df[(df["mode"]==1)&df.at_start.eq(1)&df.rule.isin(RULES)].copy()
        df["j"]=df.symbol.map(lookup)
        rows=[]
        for r,rule in enumerate(RULES):
            stock=df[df.rule==rule].set_index("j")
            for sel,ids in ranks[form][r].items():
                sample=stock.reindex(ids).dropna(subset=["nav"])
                target=(sample.nav-1>.20)&(sample.mdd<=.15)
                rows.append(dict(period=label,formation=str(dates[form].date()),start=date,end=terminal,rule=rule,
                   selector=sel,selected=len(ids),evaluated=len(sample),doubled=int((sample.nav>=2).sum()),
                   positive=int((sample.nav>1+1e-12).sum()),total20_dd15=int(target.sum()),
                   mean_return=sample.nav.mean()-1,median_return=sample.nav.median()-1,
                   example_selected=lookup["002290.SZ"] in ids))
        return rows
    with ThreadPoolExecutor(max_workers=3) as pool:rows=[r for lst in pool.map(run,cases) for r in lst]
    detail=pd.DataFrame(rows);detail.to_csv(HERE/"annual_hit_rates.csv",index=False,encoding="utf-8-sig")
    full=detail[detail.period.isin([str(x) for x in range(2014,2026)])].copy()
    full["group"]=full.selector.where(~full.selector.isin(RANDOM),"random_average")
    agg=full.groupby(["rule","group"])[["evaluated","doubled","positive","total20_dd15"]].sum()
    for key in ("doubled","positive","total20_dd15"):agg[key+"_rate"]=agg[key]/agg.evaluated
    agg.to_csv(HERE/"rare_summary.csv",encoding="utf-8-sig")
    print(agg.loc["long_ma"].round(4).to_string())


if __name__=="__main__":main()
