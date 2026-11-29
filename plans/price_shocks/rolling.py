from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from managed_run import run
from shocks import HERE,OUT,BASE,load


def main():
    _,ds,_=load(BASE/"lifetime")
    jobs=[(str(y),f"{y+3}-12-31",str(y)) for y in range(1997,2023)]
    jobs.append(("2022-11-28","2026-11-27","latest"))
    def one(spec):
        start,end,label=spec;d=run("lifetime",start,end,"window_"+label,"spring_gap_roll_quick")
        sessions=((ds>=pd.Timestamp(start))&(ds<=pd.Timestamp(end))).sum();rows=[]
        for population,select in [("inception",d.ready==1),("at_least_90pct",(d.ready==1)&(d.quoted>=.90*sessions))]:
            g=d[select];base=g[g.account=="base"].set_index("symbol")
            for rule,z in g.groupby("rule"):
                z=z.set_index("symbol");r=base.loc[z.index];rate=z.nav**.25-1
                passed=(rate>.2)&(z.mdd<=.15);prior=(r.nav>1.2**4)&(r.mdd<=.15)
                rows.append(dict(window=label,start=start,end=end,sample=population,rule=rule,n=len(z),median=z.nav.median()-1,
                                 cagr=rate.median(),mdd=z.mdd.median(),joint=passed.sum(),joint_rate=passed.mean(),positive=(z.nav>1+1e-10).sum(),
                                 gained=int((passed&~prior).sum()),lost=int((~passed&prior).sum()),sales=z.added.sum()))
        return rows
    with ThreadPoolExecutor(max_workers=2) as pool:rows=[r for block in pool.map(one,jobs) for r in block]
    pd.DataFrame(rows).to_csv(HERE/"rolling_four_years.csv",index=False,encoding="utf-8-sig")
    print("Replayed",len(jobs),"equal-length windows.")


if __name__=="__main__":main()
