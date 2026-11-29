"""Verify inputs and all headline comparisons before publishing aggregate research."""
import json
import numpy as np
import pandas as pd
from market_recovery import HERE,OUT,BASE,PREVIOUS,J,PERIODS,sources,sha,dump


def main():
    sources_ref=json.loads((HERE.parent/"peer_confirmation/verification.json").read_text(encoding="utf-8"))
    assert sha(J/"universe.csv")==sources_ref["source_universe"]
    inputs={}
    for tag in ("main","old","reserved","lifetime"):
        folder,mkt,clock=sources(tag);ref=sources_ref["inputs"][tag]
        group={key:sha(path) for key,path in [("price_wire",folder/"bars.bin"),("calendar",folder/"calendar.txt"),
              ("symbols",folder/"names.txt"),("climate",mkt/"market.txt"),("holiday",PREVIOUS/f"before_{clock}.txt")]}
        assert all(ref[k]==v for k,v in group.items()),tag
        raw=J/"indicator_selection/raw_open.bin" if clock=="present" else PREVIOUS/f"raw_{clock}.bin"
        group["raw_open"]=sha(raw);inputs[tag]=group
    path=HERE/"final_results.csv";d=pd.read_csv(path)
    annual=pd.read_csv(HERE/"lot_years.csv");assert annual.period.nunique()==30
    real=d.query("rule=='confirm_filtered' and account=='plus100' and mode==3")
    real=real[real["sample"]==real.period.map(lambda v:"observed" if v=="lifetime" else "inception")].set_index("period")
    main=real.loc["main"]
    assert (main.n,main.positive,main.joint,main.above_dd15)==(4375,4271,1351,1923)
    assert main.cagr>.2 and main.mdd<=.15
    both_costs=pd.read_csv(HERE/"combined_friction.csv").query("period=='main' and mode==4 and rule=='confirm_filtered' and account=='plus100'").iloc[0]
    assert both_costs.cagr>.2 and both_costs.mdd<=.15 and both_costs.joint==1216
    assert real.loc[["early","old","reserved"],"joint"].eq(0).all()
    for file in ["results","range_results","depth_results","failure_results","final_results"]:
        tab=pd.read_csv(HERE/f"{file}.csv")
        assert set(tab.period)==set(PERIODS) and set(tab["mode"])=={0,1,2,3}
        assert (tab["median"]>=-1.0000001).all() and (tab.mdd<=1.0000001).all()
    cap=pd.read_csv(HERE/"capital.csv").query("rule=='confirm_filtered' and account=='plus100'")
    assert set(cap.capital)=={10000,30000,100000,500000}
    assert np.isclose(cap[cap.capital==100000].cagr.iloc[0],main.cagr)
    omitted=pd.read_csv(HERE/"lot_omissions.csv")
    for stage in ("main","extension"):
        full=omitted.query("period==@stage and omitted=='full' and baseline_omitted=='none' and rule=='confirm_filtered' and account=='plus100'").iloc[0]
        for field in ("n","positive","median","mdd","buys","added"):
            assert np.isclose(full[field],real.at[stage,field])
    null=pd.read_csv(HERE/"account_placebo.csv");s=[]
    for stage,g in null.groupby("period"):
        assert len(g)==48 and set(g.seed)==set(range(48)) and g["mode"].eq(3).all()
        r=real.loc[stage]
        s.append(dict(period=stage,n=int(r.n),seeds=len(g),real_median=r["median"],real_cagr=r.cagr,real_mdd=r.mdd,real_joint=r.joint,
                      null_med=g["median"].median(),null_cagr_median=g.cagr.median() if stage!="extension" else None,
                      null_cagr_max=g.cagr.max() if stage!="extension" else None,null_dd=g.mdd.median(),
                      null_joint=g.joint.median() if stage!="extension" else None,
                      at_least_true_return=int((g["median"]>=r["median"]).sum()),
                      at_least_true_joint=int((g.joint>=r.joint).sum()) if stage!="extension" else None))
    pd.DataFrame(s).to_csv(HERE/"null_summary.csv",index=False,encoding="utf-8-sig")
    checks={key:json.loads((HERE/f"{key}.json").read_text(encoding="utf-8")) for key in
           ["prefixes","ledger_checks","bound_checks","matched_dates_check"]}
    assert checks["ledger_checks"]["portfolios"]>=1200 and checks["ledger_checks"]["max_nav_dd_weight_error"]<1e-10
    assert len(pd.read_csv(HERE/"transfer_sensitivity.csv"))==6
    assert (OUT/"stock_lookup.html").stat().st_size>1000000
    dump(HERE/"verification.json",dict(source_universe=sha(J/"universe.csv"),inputs=inputs,checks=checks,
         source_cpp={name:sha(HERE/name) for name in ["book.cpp","bound.cpp"]},wallet=sha(HERE.parent/"single_stock_overlay/budget.cpp"),
         table_hashes={f.name:sha(f) for f in sorted(HERE.glob("*.csv"))}))
    print("Checked six time spans, four execution modes, fee and capital sensitivities, 48 null calendars, and the source manifests.")


if __name__=="__main__":main()
