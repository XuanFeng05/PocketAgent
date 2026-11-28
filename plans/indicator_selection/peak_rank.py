"""Also replace the *historical ranking input* with the return from the alternative exit."""
import subprocess
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd

from data import HERE,J,OUT,R,RULES,dump,loadpan,sha
from formation import form,schedules
from plans.indicator_selection.wire import write_lists
from evaluate import subset


def main():
    names,dates,_=loadpan("all")
    subprocess.run([str(R/"runtime_layer/tmp/selection_signals.exe"),str(J/"all"),str(OUT/"peak"),"2026-11-27",
                    str(len(names)),str(OUT/"calendar.txt"),"close-peak"],check=True)
    assert sha(OUT/"peak_signals.bin")==sha(OUT/"full_signals.bin")
    form("peak","_peak");new_schedule=schedules(names,"_peak");write_lists(new_schedule,OUT/"peak_lists.txt")
    a=pd.read_parquet(OUT/"features.parquet");b=pd.read_parquet(OUT/"features_peak.parquet")
    common=["t","j","symbol","efficiency","low_vol","median_amount","past_dual_ma"]
    pd.testing.assert_frame_equal(a[common],b[common],check_exact=True)
    t=dates.get_loc("2025-09-30")
    stocks=pd.read_csv(OUT/"peak_screen_year_stocks.csv")
    stocks=stocks[(stocks["mode"]==1)&(stocks.at_start==1)&(stocks.rule=="long_ma")].set_index("symbol")
    cases=[]
    for sel,ids in new_schedule[t][0].items():
        g=stocks.reindex(names[ids]).dropna(subset=["nav"])
        cases.append(dict(selector=sel,eligible=len(g),positive=int((g.nav>1+1e-12).sum()),
                          doubled=int((g.nav>=2).sum()),doubled_dd15=int(((g.nav>=2)&(g.mdd<=.15)).sum()),
                          local_case_selected="002290.SZ" in g.index))
    pd.DataFrame(cases).to_csv(HERE/"peak_case_selection.csv",index=False,encoding="utf-8-sig")
    def run(label):
        start,end=("2014-01-01","2021-12-31") if label=="early" else ("2022-01-01","2026-11-27")
        prefix=f"peak_newrank_{label}"
        subprocess.run([str(R/"runtime_layer/tmp/selection_port.exe"),str(J),start,end,prefix,"--close-peak",str(OUT/"peak_lists.txt")],check=True)
        df=pd.read_csv(OUT/f"{prefix}_curve.csv");ref=pd.read_csv(OUT/f"peak_{label}_curve.csv")
        keep=~df.policy.str.contains("/past_rule/")|df.policy.str.startswith("dual_ma/")
        pd.testing.assert_frame_equal(df[keep],ref[keep],check_exact=True)
        rows=[]
        for name,g in df[df.policy.str.contains("/past_rule/")].groupby("policy"):
            for period,a,b,y in ([("early",start,end,8)] if label=="early" else [("main",start,"2025-12-31",4),("extension","2026",end,None)]):
                rows.append(dict(policy=name,period=period,**subset(g,a,b,y)))
        return rows
    with ThreadPoolExecutor(max_workers=2) as pool:rows=[row for group in pool.map(run,["early","main"]) for row in group]
    out=pd.DataFrame(rows);out.to_csv(HERE/"peak_reranked.csv",index=False,encoding="utf-8-sig")
    print("updated history rankings; qualifying periods",out[out.passed.eq(True)][["policy","period","cagr","mdd"]].to_dict("records"))


if __name__=="__main__":main()
