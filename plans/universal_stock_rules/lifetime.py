from pathlib import Path
import subprocess
import numpy as np
import pandas as pd
from market import HERE,J,R,OUT,dump
from old_data import main as build,load
from wallet import wire as filter_wire
from data import DATA
from days import calendar_wire
from pairs import wire as post_wire


def main():
    folder=OUT/"lifetime"
    cal=pd.read_parquet(R/"runtime_layer/data/market_parts/_global/trade_calendar.parquet")
    current=pd.DatetimeIndex(cal.loc[cal.is_trading_day,"date"]).as_unit("ns")
    early=pd.to_datetime((OUT/"reserved/calendar.txt").read_text().split())
    dates=early[early<"2000"].union(current[(current>="2000")&(current<="2026-11-27")]).sort_values()
    build(folder,"1994","2027",dates);calendar_wire(dates,folder/"holiday.txt");post_wire(dates,folder);filter_wire(folder)
    args=[str(folder),str(folder/"bars.bin"),str(folder/"market.txt"),str(folder/"pair_days.txt")]
    subprocess.run([str(R/"runtime_layer/tmp/universal_dual.exe"),*args,"1997","2026-11-27",str(OUT/"life_pair"),"none"],check=True)
    subprocess.run([str(R/"runtime_layer/tmp/universal_wallet.exe"),*args,str(folder/"entry_filter.bin"),"1997","2026-11-27",str(OUT/"life_wallet.csv")],check=True)
    summarize()


def summarize():
    folder=OUT/"lifetime"
    subprocess.run([str(R/"runtime_layer/tmp/universal_rules.exe"),str(folder),str(folder/"bars.bin"),str(folder/"market.txt"),
                    "1997","2026-11-27",str(OUT/"life_controls.csv")],check=True)
    controls=pd.read_csv(OUT/"life_controls.csv")
    controls=controls[controls.rule.isin(["ma60","macd","hold"])]
    d=pd.concat([pd.read_csv(OUT/"life_pair_stocks.csv"),pd.read_csv(OUT/"life_wallet.csv",low_memory=False)],ignore_index=True)
    d=pd.concat([d,controls],ignore_index=True)
    d["years_to_cutoff"]=(pd.Timestamp("2026-11-27")-pd.to_datetime(d.anchor)).dt.days/365.2425
    names,ds,pan=load(folder)
    valid_until={}
    for j,symbol in enumerate(names):
        valid=np.flatnonzero(pan["volume"][j]>0)
        valid_until[symbol]=ds[valid[-1]] if len(valid) else pd.NaT
    d["last_available"]=d.symbol.map(valid_until)
    d["effective_history"]=(d.last_available-pd.to_datetime(d.anchor)).dt.days/365.2425
    d=d.join(controls[controls.rule.eq("hold")].set_index(["symbol","mode"]).nav.rename("hold_nav"),on=["symbol","mode"])
    d.to_parquet(OUT/"lifetime_stocks.parquet",index=False)
    rows=[]
    for (rule,mode),g in d.groupby(["rule","mode"]):
        masks={"all_codes":np.ones(len(g),bool),"observed":g.quoted>0,"ready":g.anchor.notna(),"ready_1997":g.start_ready==1,
               "observed_3y":g.effective_history>=3,"observed_10y":g.effective_history>=10,"observed_20y":g.effective_history>=20,
               "short_history":g.effective_history<3}
        for sample,mask in masks.items():
            s=g[mask];pos=s.nav>1+1e-10;neg=s.nav<1-1e-10
            ann=s.loc[s.years_to_cutoff>=1].copy();cagr=ann.nav**(1/ann.years_to_cutoff)-1
            rows.append(dict(rule=rule,mode=mode,sample=sample,n=len(s),positive=int(pos.sum()),negative=int(neg.sum()),never=int((s.buys==0).sum()),
                  positive_rate=pos.mean(),median=s.nav.median()-1,q10=s.nav.quantile(.1)-1,worst=s.nav.min()-1,annualized_n=len(ann),median_cagr=cagr.median(),
                  meets_20_15=int(((cagr>.2)&(ann.mdd<=.15)).sum()),beats_hold=(s.nav>s.hold_nav+1e-10).mean(),
                  median_mdd=s.mdd.median(),worst_mdd=s.mdd.max()))
    result=pd.DataFrame(rows);result.to_csv(HERE/"lifetime_summary.csv",index=False,encoding="utf-8-sig")
    print(result[result.rule.eq("pair_post10")&result["mode"].eq(0)][["sample","n","positive","negative","never","median","q10","median_cagr","median_mdd"]].round(4).to_string(index=False))


if __name__=="__main__":main()
