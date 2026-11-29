"""Allow new entries according to the trailing results of independently tracked, settled trades."""
from concurrent.futures import ThreadPoolExecutor
import subprocess

import numpy as np
import pandas as pd

from research import BASE,HERE,OUT,PERIODS,R,sources,summarize,dump
KINDS=("pull","auction")
GATES=("one","both","opposite")


def score(log,dates):
    settled=log[log.closed==1].groupby("exit").net.agg(["count","median"])
    day=settled["median"].where(settled["count"]>=10).reindex(dates)
    one=day.rolling(252,min_periods=40).mean()
    three=day.rolling(756,min_periods=120).mean()
    return pd.DataFrame(dict(one=one.gt(.0025),both=one.gt(.0025)&three.gt(.0025),opposite=one.le(0))).shift(1,fill_value=False)


def prepare():
    entire=pd.DatetimeIndex(pd.to_datetime((BASE/"lifetime/calendar.txt").read_text().split()))
    records=[];checks=0
    for kind,stem in [("pull","events"),("auction","auction_trades")]:
        log=pd.read_csv(OUT/f"{stem}_lifetime.csv",parse_dates=["entry","exit"])
        flags=score(log,entire)
        for cut in ["2008-09-16","2015-06-15","2022-01-04","2024-09-30","2026-11-27"]:
            dates=entire[entire<=cut]
            # Today's outcome is unavailable before today's open.
            limited=score(log[log.exit<dates[-1]],dates)
            np.testing.assert_array_equal(flags.loc[dates],limited)
            checks+=1
        for name in ["present","reserved","old","lifetime"]:
            src=OUT/f"{'auction_days' if kind=='auction' else 'calendar'}_{name}.txt"
            table=pd.read_csv(src,sep=" ");ds=pd.DatetimeIndex(pd.to_datetime(table.date))
            for gate in GATES:
                schedule=table.assign(gate=flags[gate].reindex(ds,fill_value=False).astype(int).to_numpy())
                schedule.to_csv(OUT/f"gate_{kind}_{gate}_{name}.txt",sep=" ",index=False)
        for y,g in flags[flags.index.year>=1997].groupby(flags[flags.index.year>=1997].index.year):
            records.append(dict(kind=kind,year=y,sessions=len(g),**g.sum().to_dict()))
    pd.DataFrame(records).to_csv(HERE/"gate_days.csv",index=False,encoding="utf-8-sig")
    return checks


def evaluate(job):
    stage,tag,a,b,years,kind,gate=job
    folder,mkt,clock=sources(stage);label=f"{kind}_{gate}_{tag}";out=OUT/f"gate_{label}.csv"
    exe=R/"runtime_layer/tmp"/("ordinary_auction.exe" if kind=="auction" else "ordinary_pullbacks.exe")
    subprocess.run([str(exe),str(folder),str(mkt/"market.txt"),str(OUT/f"gate_{kind}_{gate}_{clock}.txt"),
                    a,b,str(out),str(OUT/f"gate_trades_{label}.csv"),"none","gated"],check=True)
    data=pd.read_csv(out,low_memory=False)
    data.to_parquet(OUT/f"gate_{label}.parquet",index=False)
    incumbent=pd.read_parquet(OUT/f"{'auction_' if kind=='auction' else ''}{tag}.parquet",filters=[("account","==","base")])
    left=data[data.account=="base"].set_index(["symbol","mode"]).sort_index()
    right=incumbent.set_index(["symbol","mode"]).sort_index()
    for m in set(right.index.get_level_values("mode")):
        np.testing.assert_allclose(left.xs(m,level="mode").nav,right.xs(m,level="mode").nav,atol=1e-10)
    rows=summarize(data,tag,years,b,stage=="lifetime")
    return [dict(kind=kind,gate=gate,**r) for r in rows if r["account"] in ("alone","rotated","quarter")]


def main():
    prefixes=prepare()
    periods=[(tag,tag,a,b,y) for tag,(a,b,y) in PERIODS.items()]
    periods.extend([("main" if y<2026 else "extension",str(y),str(y),min(f"{y}-12-31","2026-11-27"),None) for y in range(2022,2027)])
    jobs=[(*p,kind,gate) for p in periods for kind in KINDS for gate in GATES]
    with ThreadPoolExecutor(max_workers=2) as pool:rows=[r for block in pool.map(evaluate,jobs) for r in block]
    pd.DataFrame(rows).to_csv(HERE/"gate_results.csv",index=False,encoding="utf-8-sig")
    dump(HERE/"gate_validation.json",dict(prefixes=prefixes,calendar_rule_replays=len(jobs)))
    print("Checked",prefixes,"gate prefixes and",len(jobs),"complete calendar replays.")


if __name__=="__main__":main()
