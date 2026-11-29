"""Verify aggregate outputs, timing bounds, variance controls, provenance and ledger integrity."""
import json
import numpy as np
import pandas as pd
from study_stage import HERE,OUT,PRIOR,PREVIOUS,J,PERIODS,sources,dump,sha


def main():
    prev=json.loads((HERE.parent/"market_reclaims/verification.json").read_text(encoding="utf-8"))
    assert sha(J/"universe.csv")==prev["source_universe"]
    inputs={}
    for tag in ("main","old","reserved","lifetime"):
        folder,market,clock=sources(tag)
        raw=J/"indicator_selection/raw_open.bin" if clock=="present" else PREVIOUS/f"raw_{clock}.bin"
        data={k:sha(path) for k,path in [("price_wire",folder/"bars.bin"),("symbols",folder/"names.txt"),
               ("calendar",folder/"calendar.txt"),("climate",market/"market.txt"),("raw_open",raw)]}
        assert all(prev["inputs"][tag][k]==v for k,v in data.items())
        data["buy_sell_clock"]=sha(PRIOR/f"failure_{clock}.txt")
        for key in ("history","freq","cls","spring"):data[key]=sha(OUT/f"{key}_{clock}.bin")
        inputs[tag]=data
    files=("results","weighted_results","guard_results","frequency_results","cluster_results","spring_results")
    for f in files:
        d=pd.read_csv(HERE/f"{f}.csv")
        assert set(d.period)==set(PERIODS) and set(d["mode"])==set(range(5))
        assert d["median"].min()>=-1 and d.mdd.max()<=1+1e-9
    for f in ("annual","weighted_years","guard_years","frequency_years","cluster_years","spring_years"):
        assert len(pd.read_csv(HERE/f"{f}.csv").period.unique())==30
    for f in ("capital","weighted_capital","guard_capital","frequency_capital","cluster_capital","spring_capital"):
        assert set(pd.read_csv(HERE/(f+".csv")).capital)=={10000,30000,100000,500000}
    c=pd.read_csv(HERE/"candidates.csv").query("period=='main' and rule=='l_exit'").iloc[0]
    assert (c.n,c.positive,c.joint,c.annual20,c.dd15)==(4375,4273,1651,2209,3160)
    bounds=pd.read_csv(HERE/"coverage_bounds.csv");whole=bounds[bounds.period=="main"].iloc[0]
    assert (whole.tested,whole.best_single,whole.any_with_hindsight)==(115,1651,2554)
    k=pd.read_csv(HERE/"joint_windows.csv").query("periods=='old/early/main' and rule=='oracle_policy_per_stock_and_period'").iloc[0]
    assert (k.n,k.joint_all)==(1061,1)
    z=pd.read_csv(HERE/"permutation_results.csv");ref=pd.read_csv(HERE/"cluster_results.csv")
    ref=ref[(ref["mode"]==3)&ref.rule.eq("cluster126")&(ref["sample"]==ref.period.map(lambda t:"observed" if t=="lifetime" else "inception"))].set_index("period")
    together=[]
    for tag,group in z.groupby("period"):
        assert len(group)==48;real=ref.loc[tag]
        together.append(dict(period=tag,seeds=len(group),unique_account_medians=group["median"].nunique(),
            true_median=real["median"],permuted_median=group["median"].median(),higher=(group["median"]>real["median"]+1e-9).sum(),
            equal=np.isclose(group["median"],real["median"],rtol=0,atol=1e-9).sum(),low=group["median"].min(),high=group["median"].max(),
            true_joint=real.joint,joint_low=group.joint.min(),joint_high=group.joint.max()))
    pd.DataFrame(together).to_csv(HERE/"permutation_summary.csv",index=False,encoding="utf-8-sig")
    dormancy=[]
    for tag,(a,b,y) in PERIODS.items():
        _,_,clock=sources(tag);days=pd.read_csv(PRIOR/f"failure_{clock}.txt",sep=" ",usecols=["date"])
        total=int(days.date.between(a,b).sum())
        d=pd.read_parquet(OUT/f"guard_{tag}.parquet",filters=[("mode","==",3)])
        for key,g in d.groupby("rule"):
            z=g[g.quoted.gt(0) if tag=="lifetime" else g.ready.eq(1)]
            # For lifetime count age from each security's own evaluation start.
            ds=pd.DatetimeIndex(pd.to_datetime(days.date))
            duration=(ds.searchsorted(pd.Timestamp(b),side="right")-ds.get_indexer(pd.to_datetime(z.anchor).fillna(pd.Timestamp(b)))) if tag=="lifetime" else total
            off=z.off.to_numpy()/np.maximum(1,duration)
            dormant=z.still_off.eq(1);dormancy.append(dict(period=tag,rule=key,n=len(z),pauses=z.pauses.median(),days_off=z.off.median(),
                       median_fraction_off=np.median(off),latest_off=int(dormant.sum()),over_half_off=int((off>.5).sum()),price_stops=z.price_stops.sum()))
    pd.DataFrame(dormancy).to_csv(HERE/"pauses.csv",index=False,encoding="utf-8-sig")
    checks={f:json.loads((HERE/(f+".json")).read_text(encoding="utf-8")) for f in ("ledger_checks","extra_checks","paper_checks","permutation_dates")}
    assert sum(checks["ledger_checks"]["cases"].values())>=2200 and checks["extra_checks"]["locked_new_tranche_cases"]==10
    assert (OUT/"stock_lookup.html").stat().st_size>1000000
    dump(HERE/"verification.json",dict(source_universe=sha(J/"universe.csv"),inputs=inputs,independent=checks,
         wallet_source=sha(HERE.parent/"single_stock_overlay/budget.cpp"),policies=sha(HERE/"staged.cpp"),
         paper_guard=sha(HERE/"guards.hpp"),table_hashes={f.name:sha(f) for f in sorted(HERE.glob("*.csv"))}))
    print("Verified 115 strategy labels, six windows, five execution modes, independent accounts, oracle coverage and the publication tables.")


if __name__=="__main__":main()
