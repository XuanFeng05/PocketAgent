"""Evaluate equal rules on every account, using the same stock under each pair of policies."""
from pathlib import Path
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"universal_stock_rules"))
from market import OUT as BASE,J,R,loadpan,dump,sha
OUT=BASE/"idle_study";OUT.mkdir(exist_ok=True)
PERIODS={"reserved":("1997","2003-12-31",7),"old":("2004","2013-12-31",10),"early":("2014","2021-12-31",8),
         "main":("2022","2025-12-31",4),"extension":("2026","2026-11-27",None),"lifetime":("1997","2026-11-27",None)}


def lifetime_cagr(nav,anchor,end):
    span=(pd.Timestamp(end)-pd.to_datetime(anchor)).dt.days/365.2425
    return (nav**(1/span.where(span>=1))-1).where(span>=1)


def run_one(item,div=False):
    stage,(a,b,years)=item
    special=stage in ("reserved","old","lifetime")
    folder=BASE/("historical" if stage=="old" else stage) if special else J/"all"
    signals=folder if special else BASE
    tag=("div_" if div else "")+stage;prefix=OUT/(tag+".csv")
    cmd=[str(R/"runtime_layer/tmp/idle_rule.exe"),str(folder),str(folder/"bars.bin"),str(signals/"market.txt"),
                    str(signals/"pair_days.txt"),a,b,str(prefix)]
    if div:cmd.append(str(OUT/("div_"+(stage if special else "present")+".bin")))
    parquet=OUT/(tag+".parquet")
    if "--cached" in sys.argv:
        x=pd.read_parquet(parquet)
    else:
        subprocess.run(cmd,check=True)
        x=pd.read_csv(prefix,low_memory=False);x.to_parquet(parquet,index=False)
    original=pd.read_parquet(BASE/("lifetime_stocks.parquet" if stage=="lifetime" else f"pair_{stage}.parquet"))
    base=x[x.rule=="baseline"].set_index(["symbol","mode"]).sort_index()
    reference=original[original.rule=="pair_post10"].set_index(["symbol","mode"]).sort_index()
    assert base.index.equals(reference.index)
    for key in ["nav","mdd"]:
        np.testing.assert_allclose(base[key],reference[key],atol=1e-10,rtol=1e-11)
    rows=[]
    for (rule,mode),g in x.groupby(["rule","mode"]):
        g=g.set_index("symbol")
        for sample,sel in [("ready",g.ready==1),("observed",g.quoted>0)]:
            z=g[sel];h=base.xs(mode,level="mode").loc[z.index]
            r=z.nav-1;br=h.nav-1;positive=r>1e-10;negative=r< -1e-10
            cagr=z.nav**(1/years)-1 if years else None
            if stage=="lifetime":
                cagr=lifetime_cagr(z.nav,z.anchor,b)
            rows.append(dict(period=stage,rule=rule,mode=mode,sample=sample,n=len(z),positive=int(positive.sum()),negative=int(negative.sum()),
                 zero_trades=int(z.orders.eq(0).sum()),win_fraction=positive.mean(),median=r.median(),q10=r.quantile(.10),worst=r.min(),
                 median_cagr=cagr.median() if cagr is not None else None,median_mdd=z.mdd.median(),q90_mdd=z.mdd.quantile(.9),
                 good_risk=int((positive&z.mdd.le(.15)).sum()),goals=int((cagr.gt(.20)&z.mdd.le(.15)).sum()) if cagr is not None else None,
                 saved=int(((br< -1e-10)&positive).sum()),lost=int(((br>1e-10)&negative).sum()),
                 lost_or_flat=int(((br>1e-10)&~positive).sum()),both_better=int(((z.nav>h.nav+1e-10)&(z.mdd<h.mdd-1e-10)).sum()),
                 avg_weight=z.avg_weight.mean(),median_orders=z.orders.median()))
    return rows


def main():
    div="--div" in sys.argv
    with ThreadPoolExecutor(max_workers=2) as ex:rows=[r for group in ex.map(lambda item:run_one(item,div),PERIODS.items()) for r in group]
    s=pd.DataFrame(rows);s.to_csv(HERE/("dividend.csv" if div else "results.csv"),index=False,encoding="utf-8-sig")
    for stage in ("main","early","old","extension"):
        g=s[(s.period==stage)&(s["mode"]==0)&(s["sample"]=="ready")]
        print(stage,g.nlargest(6,"win_fraction")[["rule","win_fraction","median","q10","median_mdd","saved","lost"]].round(3).to_string(index=False),flush=True)


if __name__=="__main__":main()
