"""Audit the complete research panel, including dated gate inputs and per-stock controls."""
import json
import numpy as np
import pandas as pd
from research import HERE,BASE,OUT,PREVIOUS,J,PERIODS,dump,sha,sources


def main():
    old_folder=HERE.parent/"single_stock_overlay"
    identity=json.loads((old_folder/"verification.json").read_text(encoding="utf-8"))
    hashes={}
    for tag,label in [("main","present"),("old","historical"),("reserved","reserved"),("lifetime","lifetime")]:
        folder,market,clock=sources(tag)
        expected=identity["input_panels"][label]
        actual={k:sha(path) for k,path in [("price_wire",folder/"bars.bin"),("symbols",folder/"names.txt"),
                 ("calendar",folder/"calendar.txt"),("climate",market/"market.txt")]}
        assert actual==expected
        hashes[tag]={**actual,"holiday_schedule":sha(PREVIOUS/f"before_{clock}.txt")}
    assert sha(J/"universe.csv")==identity["universe"]
    controls=pd.read_csv(HERE/"comparison.csv").query("sample=='inception' and account=='base' and mode==0").set_index("period")
    decisions=[]
    intervals=["reserved","old","early","main"]
    for name,file in [("pull","comparison"),("auction","auction_results"),("horizon","longer_holds"),("gated","gate_results")]:
        table=pd.read_csv(HERE/(file+".csv"))
        table=table[(table["mode"]==0)&(table["sample"]=="inception")&table.period.isin(intervals)&table.account.isin(["quarter","rotated"])]
        if name=="horizon":table=table[~table.rule.str.endswith("_short")]
        table["label"]=table.rule+"_"+table.gate if name=="gated" else table.rule
        for (rule,account),g in table.groupby(["label","account"]):
            z=g.set_index("period").loc[intervals];c=controls.loc[intervals]
            higher=z.median_cagr>c.median_cagr+1e-10;not_riskier=z.median_mdd<=c.median_mdd+1e-10
            decisions.append(dict(family=name,rule=rule,account=account,complete_periods=len(z),
                 higher_cagr=int(higher.sum()),no_higher_dd=int(not_riskier.sum()),both=int((higher&not_riskier).sum()),
                 same_or_higher_cagr_no_higher_dd=int(((z.median_cagr>=c.median_cagr-1e-10)&not_riskier).sum()),
                 periods_more_joint=int((z.joint>c.joint).sum()),periods_joint_all=int((z.joint==z.n).sum()),
                 min_coverage=z.positive_rate.min(),main_cagr=z.at["main","median_cagr"],main_dd=z.at["main","median_mdd"]))
    frontier=pd.DataFrame(decisions)
    frontier.to_csv(HERE/"decision_table.csv",index=False,encoding="utf-8-sig")
    cases=[]
    for kind,prefix in [("pull","events"),("auction","auction_trades")]:
        trades=pd.read_csv(OUT/f"{prefix}_main.csv")
        own=trades[(trades.symbol=="002290.SZ")&(trades.closed==1)].sort_values("net")
        for label,row in [("worst",own.iloc[0]),("best",own.iloc[-1])]:
            cases.append(dict(kind=kind,selection=label,**row.to_dict()))
    pd.DataFrame(cases).to_csv(HERE/"dated_examples.csv",index=False,encoding="utf-8-sig")
    exits=pd.read_csv(HERE/"exit_comparison.csv")
    for (period,kind),g in exits.groupby(["period","kind"]):
        z=g.set_index("variant")
        assert z.at["oracle_both","median"]>=z.at["fixed","median"]-1e-9
        if period!="extension":assert z.at["oracle_both","annual20"]>=z.at["fixed","annual20"]
    annual=pd.read_csv(HERE/"years.csv")
    assert annual.period.nunique()==30 and len(pd.read_csv(HERE/"auction_years.csv").period.unique())==30
    assert len(pd.read_csv(HERE/"gate_days.csv"))==60 and len(frontier)==80
    checkfiles=["audit","gate_validation","exit_checks","long_controls","long_independent"]
    checks={s:json.loads((HERE/f"{s}.json").read_text(encoding="utf-8")) for s in checkfiles}
    assert checks["audit"]["stock_accounts"]==1248 and checks["long_independent"]["cases"]==180
    assert np.isclose(controls.at["main","median_cagr"],.10347,atol=.00001)
    dump(HERE/"verification.json",dict(universe=sha(J/"universe.csv"),inputs=hashes,tests=checks,
         candidate_account_comparisons=len(frontier),full_four_period_improvements=int(frontier.both.eq(4).sum()),
         tables={f.name:sha(f) for f in sorted(HERE.glob("*.csv"))}))
    print(frontier.sort_values(["both","higher_cagr"],ascending=False).head(6).to_string(index=False))


if __name__=="__main__":main()
