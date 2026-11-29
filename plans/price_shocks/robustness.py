from concurrent.futures import ThreadPoolExecutor
import pandas as pd
import numpy as np
from managed_run import run
from research_shocks import stats
from shocks import HERE,OUT,BASE,PERIODS


def main():
    def remove(date):
        d=run("main","2022","2025-12-31","without_buy_"+date,"spring_gap_quick",omit="skip_buy_"+date)
        return [dict(omitted_entry=date,**r) for r in stats(d,"main",4,"2025-12-31","inception")]
    with ThreadPoolExecutor(max_workers=2) as pool:rows=[r for g in pool.map(remove,["2022-04-28","2025-01-09","2025-04-10"]) for r in g]
    pd.DataFrame(rows).to_csv(HERE/"without_core_entry.csv",index=False,encoding="utf-8-sig")
    rec=[];underlying=[];impact=[]
    for stage,(a,b,y) in PERIODS.items():
        d=pd.read_parquet(OUT/f"spring_gap_{stage}.parquet",filters=[("rule","in",["base","volume_gap100"])])
        for mode in (0,3,4):
            g=d[(d["mode"]==mode)&(d.quoted.gt(0) if stage=="lifetime" else d.ready.eq(1))]
            z=g[g.rule=="volume_gap100"].set_index("symbol");old=g[g.rule=="base"].set_index("symbol").loc[z.index]
            duration=(pd.Timestamp(b)-pd.to_datetime(z.anchor)).dt.days/365.2425 if stage=="lifetime" else None
            if stage=="lifetime":
                passed=z.nav**(1/duration.where(duration>=1))-1>.2;prev=old.nav**(1/duration.where(duration>=1))-1>.2
            elif y:
                passed=z.nav>1.2**y;prev=old.nav>1.2**y
            else:continue
            p=z.mdd<=.15;q=old.mdd<=.15;success=passed&p;before=prev&q
            rec.append(dict(period=stage,mode=mode,n=len(z),current=int(success.sum()),prior=int(before.sum()),gained=int((success&~before).sum()),
                       lost=int((~success&before).sum()),previously_only_dd_failed=int((success&prev&~q).sum()),
                       previously_only_return_failed=int((success&~prev&q).sum()),previously_both_failed=int((success&~prev&~q).sum())))
            if mode==0:
                hold=pd.read_parquet(BASE/("lifetime_stocks.parquet" if stage=="lifetime" else stage+".parquet"),
                      filters=[("rule","==","hold"),("mode","==",0)]).set_index("symbol").loc[z.index]
                more=z.nav>hold.nav+1e-10;less=z.mdd<hold.mdd-1e-10
                underlying.append(dict(period=stage,n=len(z),outperformed=more.sum(),lower_dd=less.sum(),both=(more&less).sum(),
                                  hold_median=hold.nav.median()-1,hold_dd=hold.mdd.median()))
            if mode==3 and stage=="main":
                adjusted=z.nav.copy()
                for r in pd.read_csv(HERE/"transfers.csv").itertuples():adjusted.at[r.old]=1+r.first_open_low
                for label,series in [("archived_stress",z.nav),("three_exchanges_recognized",adjusted)]:
                    impact.append(dict(case=label,n=len(series),median=series.median()-1,positive=int((series>1+1e-10).sum()),loss50=int((series<.5).sum()),
                                       worst=series.min()-1,worst_symbol=series.idxmin()))
    for name,data in [("target_transitions",rec),("buy_hold",underlying),("transfer_effect",impact)]:
        pd.DataFrame(data).to_csv(HERE/f"{name}.csv",index=False,encoding="utf-8-sig")
    annual=pd.read_csv(HERE/"spring_gap_years.csv");old=annual[annual.account=="base"].set_index("period")
    new=annual[annual.rule=="volume_gap100"].set_index("period").loc[old.index]
    x=pd.DataFrame(dict(year=old.index,cohort=old.n,baseline=old["median"],candidate=new["median"],old_mdd=old.mdd,new_mdd=new.mdd))
    x.to_csv(HERE/"annual_comparison.csv",index=False,encoding="utf-8-sig")


if __name__=="__main__":main()
