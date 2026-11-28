"""Compare loss budget implied by the fixed five equal slots, using only the entry-time stop."""
import numpy as np
import pandas as pd

from inputs import HERE, J, OUT, loadpan


def main():
    names,dates,pan=loadpan("all")
    lookup={s:i for i,s in enumerate(names)}
    c=pd.read_csv(J/"all"/"calendar.txt",sep=" ",header=None)
    weeks=c[1].to_numpy()
    records=[]
    for stage, end in [("early","2021-12-31"),("main","2025-12-31")]:
        f=pd.read_csv(OUT/f"{stage}_original_fills.csv")
        f=f[(f.stress==0)&(f.side=="B")&(f.date<=end)]
        for name,g in f.groupby("strategy"):
            distances=[]
            for fill in g.itertuples():
                i=dates.get_loc(fill.date);j=lookup[fill.symbol]
                if name.startswith("month_"):
                    last_end=weeks[i]-1
                    prior_end=weeks[last_end]-1
                    start=weeks[prior_end]
                    prices=pan['low'][j,start:last_end+1]
                    valid=pan['volume'][j,start:last_end+1]>0
                    stop=prices[valid].min()
                else:
                    stop=pan['low'][j,i-2:i].min()
                assert stop>0 and stop<fill.price
                distances.append(1-stop/fill.price)
            records.append(dict(stage=stage,strategy=name,buys=len(distances),
                                median_entry_stop=np.median(distances),p25=np.quantile(distances,.25),
                                p75=np.quantile(distances,.75)))
    df=pd.DataFrame(records)
    df.to_csv(HERE/"entry_stops.csv",index=False,encoding="utf-8-sig")
    print(df[(df.stage=="main") & df.strategy.str.endswith("_full")].to_string(index=False))


if __name__=="__main__":
    main()
