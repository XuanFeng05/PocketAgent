from concurrent.futures import ThreadPoolExecutor
import subprocess
import sys

import numpy as np
import pandas as pd

from research import HERE, OUT, R, PREVIOUS, PERIODS, sources, summarize


def launch(tag,a,b,label,exclude="none",primary=False):
    folder,market,clock=sources(tag)
    result=OUT/f"auction_{label}.csv"
    subprocess.run([str(R/"runtime_layer/tmp/ordinary_auction.exe"),str(folder),str(market/"market.txt"),
                    str(OUT/f"auction_days_{clock}.txt"),a,b,str(result),str(OUT/f"auction_trades_{label}.csv"),
                    exclude,"primary" if primary else "all"],check=True)
    frame=pd.read_csv(result,low_memory=False)
    frame.to_parquet(OUT/f"auction_{label}.parquet",index=False)
    return frame


def period(tag):
    a,b,y=PERIODS[tag]
    d=launch(tag,a,b,tag)
    base=d[(d.account=="base")&(d["mode"]<3)].set_index(["symbol","mode"]).sort_index()
    old=pd.read_parquet(OUT/f"{tag}.parquet",filters=[("account","==","base")]).set_index(["symbol","mode"]).sort_index()
    assert old.index.equals(base.index)
    for field in ("nav","mdd","buys"):np.testing.assert_allclose(base[field],old[field],atol=1e-10,rtol=1e-10)
    metrics=summarize(d,tag,y,b,tag=="lifetime")
    for row in metrics:
        if row["account"]!="alone":continue
        v=d[(d.rule==row["rule"])&(d.account=="alone")&(d["mode"]==row["mode"])]
        v=v[v.ready==1] if row["sample"]=="inception" else v[v.quoted>0]
        row["eligible_median"]=v.eligible.median()
        row["fill_rate"]=v.buys.sum()/max(1,v.eligible.sum())
    print(tag,len(d),flush=True)
    return metrics


def annual(year):
    tag=next(k for k,(a,b,_) in PERIODS.items() if k!="lifetime" and int(a)<=year<=int(b[:4]))
    end=min(f"{year}-12-31",PERIODS[tag][1])
    d=launch(tag,str(year),end,str(year),primary=True)
    return [r for r in summarize(d,str(year),None,end) if r["sample"]=="inception"]


def main():
    for key in ("present","reserved","old","lifetime"):
        s=pd.read_csv(PREVIOUS/f"before_{key}.txt",sep=" ",usecols=["date","nat_pre_both"])
        s["weekday"]=pd.to_datetime(s.date).dt.dayofweek
        s.to_csv(OUT/f"auction_days_{key}.txt",sep=" ",index=False)
    if "--annual" in sys.argv:
        with ThreadPoolExecutor(max_workers=2) as pool:
            rows=[r for result in pool.map(annual,range(1997,2027)) for r in result]
        pd.DataFrame(rows).to_csv(HERE/"auction_years.csv",index=False,encoding="utf-8-sig")
        return
    with ThreadPoolExecutor(max_workers=2) as pool:
        rows=[r for block in pool.map(period,["main","early","extension","old","reserved","lifetime"]) for r in block]
    pd.DataFrame(rows).to_csv(HERE/"auction_results.csv",index=False,encoding="utf-8-sig")
    d=launch("main","2022","2025-12-31","main_without_2024",exclude="2024",primary=True)
    pd.DataFrame(summarize(d,"main_without_2024",4,"2025-12-31")).to_csv(HERE/"auction_without_2024.csv",index=False,encoding="utf-8-sig")
    log=pd.read_csv(OUT/"auction_trades_lifetime.csv",parse_dates=["entry","exit"])
    log["year"]=log.entry.dt.year
    rows=[]
    for year,g in [*log.groupby("year"),("all",log)]:
        z=g[g.closed==1]
        rows.append(dict(year=year,entries=len(g),closed=len(z),stocks=g.symbol.nunique(),entry_gap=g.entry_gap.median(),
                         median_first_day=g.first_day.median(),median_next_gap=z.next_gap.median(),median_next_day=z.next_day.median(),
                         net_median=z.net.median(),net_mean=z.net.mean(),win_rate=z.net.gt(0).mean()))
    pd.DataFrame(rows).to_csv(HERE/"auction_trades.csv",index=False,encoding="utf-8-sig")


if __name__=="__main__":main()
