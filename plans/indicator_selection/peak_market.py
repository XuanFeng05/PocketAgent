"""Apply the screenshot-motivated alternative exit to all names/windows and the frozen 318 portfolios."""
import sys
import subprocess
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from data import HERE,J,OUT,R,RULES,dump
from evaluate import subset
from broker_audit import simulate,prices,minute_groups
sys.path.insert(0,str(HERE.parent/"stock_indicator_replay"))
from run import PERIODS


def main():
    jobs=[("stock",key,a,b) for key,(a,b) in PERIODS.items()]+[("book","early","2014-01-01","2021-12-31"),
                                                                 ("book","main","2022-01-01","2026-11-27")]
    def launch(job):
        mode,key,a,b=job;prefix="peak_"+key
        if mode=="stock":
            args=[str(R/"runtime_layer/tmp/selection_stock.exe"),str(J/"all"),a,b,str(OUT/prefix),"002290.SZ","close-peak"]
        else:args=[str(R/"runtime_layer/tmp/selection_port.exe"),str(J),a,b,prefix,"--close-peak"]
        subprocess.run(args,check=True)
    with ThreadPoolExecutor(max_workers=3) as pool:list(pool.map(launch,jobs))
    records=[];control=0
    for period in PERIODS:
        df=pd.read_csv(OUT/f"peak_{period}_stocks.csv")
        old=pd.read_csv(J/f"stock_indicator_replay/{period}_stocks.csv")
        no_stop=["dual_ma","macd_no_stop","boll_no_stop"]
        pd.testing.assert_frame_equal(df[df.rule.isin(no_stop)],old[old.rule.isin(no_stop)],check_exact=True)
        control+=len(df[df.rule.isin(no_stop)])
        for keys,g in df[(df.at_start==1)&df.rule.isin(RULES)].groupby(["rule","mode"]):
            same=old.loc[g.index];assert (same.symbol==g.symbol).all()
            records.append(dict(period=period,rule=keys[0],mode=keys[1],n=len(g),
                          median_peak=g.nav.median()-1,median_fixed=same.nav.median()-1,
                          positive_peak=(g.nav>1+1e-12).mean(),positive_fixed=(same.nav>1+1e-12).mean(),
                          doubled_peak=int((g.nav>=2).sum()),doubled_fixed=int((same.nav>=2).sum()),
                          doubled_dd15_peak=int(((g.nav>=2)&(g.mdd<=.15)).sum()),
                          doubled_dd15_fixed=int(((same.nav>=2)&(same.mdd<=.15)).sum()),
                          example_peak=g.loc[g.symbol=="002290.SZ","nav"].mean()-1,
                          example_peak_mdd=g.loc[g.symbol=="002290.SZ","mdd"].mean(),
                          example_fixed_mdd=same.loc[same.symbol=="002290.SZ","mdd"].mean(),
                          example_fixed=same.loc[same.symbol=="002290.SZ","nav"].mean()-1))
    pd.DataFrame(records).to_csv(HERE/"peak_stock_summary.csv",index=False,encoding="utf-8-sig")
    f=prices();nav,events=simulate(f,minute_groups(f),"next","close_peak",10,"daily")
    example=pd.read_csv(OUT/"peak_screen_year_example.csv");example=example[example.rule=="long_ma"]
    np.testing.assert_allclose(nav,example.nav.to_numpy(),rtol=1e-12)
    metrics=[];account_checks=0
    for label in ("early","main"):
        df=pd.read_csv(OUT/f"peak_{label}_curve.csv");old=pd.read_csv(OUT/f"{label}_curve.csv")
        no_stop=df.policy.str.startswith("dual_ma/")
        pd.testing.assert_frame_equal(df[no_stop],old[no_stop],check_exact=True)
        account_checks+=int(no_stop.sum())
        spans=[("early","2014","2021-12-31",8)] if label=="early" else [("main","2022","2025-12-31",4),("extension","2026","2026-11-27",None)]
        for k,g in df.groupby("policy"):
            for period,a,b,y in spans:metrics.append(dict(policy=k,period=period,**subset(g,a,b,y)))
    results=pd.DataFrame(metrics)
    results.to_csv(HERE/"peak_accounts.csv",index=False,encoding="utf-8-sig")
    dump(OUT/"peak_checks.json",dict(single_control_rows=control,portfolio_control_rows=account_checks,
        example_daily_nav=len(nav),sample_orders=len(events)))
    print(results[results.policy.isin(["long_ma/low_vol/plain/10","macd/low_vol/weekly/10"])][["policy","period","total","cagr","mdd"]].round(4).to_string(index=False))
    print("period target hits",results[results.passed.eq(True)][["policy","period","cagr","mdd"]].to_dict("records"))


if __name__=="__main__":main()
