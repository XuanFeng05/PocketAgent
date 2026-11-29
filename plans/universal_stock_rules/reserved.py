import subprocess
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from market import HERE,OUT,R,dump
from data import DATA
from old_data import main as build,load
from run import execute,tables
from days import calendar_wire
from pairs import wire as post_wire
from wallet import wire as risk_wire

def main():
    folder=OUT/"reserved";dts=[]
    for code in ("000001_SH","399001_SZ"):
        p=next((DATA/"market_parts").glob("bucket=*/"+code+"/daily_none.parquet"))
        d=pd.DatetimeIndex(pd.read_parquet(p,columns=["datetime"]).datetime).as_unit("ns")
        dts.append(d[(d>="1994")&(d<"2004")])
    ds=dts[0].union(dts[1]).sort_values()
    official=pd.read_parquet(R/"runtime_layer/data/market_parts/_global/trade_calendar.parquet")
    off=pd.DatetimeIndex(official.loc[official.is_trading_day,"date"]).as_unit("ns")
    overlap=off[(off>="2000")&(off<"2004")]
    dump(OUT/"reserved_calendar.json",dict(disagreement=dts[0].symmetric_difference(dts[1]).strftime("%Y-%m-%d").tolist(),
             overlapping_official_disagreement=ds[ds>="2000"].symmetric_difference(overlap).strftime("%Y-%m-%d").tolist()))
    ds=ds[ds<"2000"].union(overlap).sort_values()
    build(folder,"1994","2004",ds);calendar_wire(ds,folder/"holiday.txt");post_wire(ds,folder);risk_wire(folder)
    hold=execute("reserved","1997","2003-12-31",source=(folder,folder/"bars.bin",folder/"market.txt"))
    jobs=[("pair","universal_dual",[str(folder/"market.txt"),str(folder/"pair_days.txt"),"1997","2003-12-31",str(OUT/"pair_reserved_none"),"none"]),
          ("wallet","universal_wallet",[str(folder/"market.txt"),str(folder/"pair_days.txt"),str(folder/"entry_filter.bin"),"1997","2003-12-31",str(OUT/"wallet_reserved.csv")])]
    def run(job):
        prefix,exe,params=job
        subprocess.run([str(R/f"runtime_layer/tmp/{exe}.exe"),str(folder),str(folder/"bars.bin"),*params],check=True)
        src=OUT/("pair_reserved_none_stocks.csv" if prefix=="pair" else "wallet_reserved.csv")
        f=pd.read_csv(src,low_memory=False);f.to_parquet(OUT/f"{prefix}_reserved.parquet",index=False)
        return f
    with ThreadPoolExecutor(max_workers=2) as pool:pair,wallet=list(pool.map(run,jobs))
    s=combine(hold,pair,wallet)
    s.to_csv(HERE/"reserved_summary.csv",index=False,encoding="utf-8-sig")
    print(s[s.rule.isin(["pair_spring_post","spring_wallet","post10_wallet","spring_wallet_floor","wash_target","spring_post","ma60","hold"])&s["mode"].eq(0)&s["sample"].eq("inception")][["rule","n","positive_rate","median","q10","median_mdd","negative","zero_trades"]].round(4).to_string(index=False))

def combine(hold,pair,wallet):
    combined=pd.concat([hold[~hold.rule.isin(pair.rule.unique())],pair,wallet],ignore_index=True)
    assert not combined.duplicated(["symbol","rule","mode"]).any()
    return pd.DataFrame(tables(combined,"reserved",7))

if __name__=="__main__":main()
