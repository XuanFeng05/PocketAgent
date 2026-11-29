from concurrent.futures import ThreadPoolExecutor
import subprocess
import sys

import numpy as np
import pandas as pd

from study_stage import HERE,OUT,PRIOR,PREVIOUS,J,PERIODS,sources,EXE,summarize
from past_event import NAMES


def family():return "guard" if "--guard" in sys.argv else "weighted"


def run(stage,start,end,label,quick=False,omit="none",capital=100000):
    f,m,clock=sources(stage);raw=J/"indicator_selection/raw_open.bin" if clock=="present" else PREVIOUS/f"raw_{clock}.bin"
    path=OUT/f"{family()}_{label}.csv"
    subprocess.run([str(EXE),str(f),str(m/"market.txt"),str(PRIOR/f"failure_{clock}.txt"),str(raw),start,end,
          str(path),str(OUT/f"empty_{label}.csv"),"quick" if quick else str(capital),omit,
          str(OUT/f"history_{clock}.txt"),str(OUT/f"history_{clock}.bin"),str(OUT/"weight_names.txt"),
          *(["guard"] if family()=="guard" else [])],check=True)
    d=pd.read_csv(path,low_memory=False);d.to_parquet(OUT/f"{family()}_{label}.parquet",index=False)
    return d


def regular(tag):
    a,b,y=PERIODS[tag];d=run(tag,a,b,tag)
    left=d[d.rule=="full"].set_index(["symbol","mode"]).sort_index()
    right=pd.read_parquet(OUT/f"{tag}.parquet",filters=[("rule","==","full")]).set_index(left.index.names).sort_index()
    assert left.index.equals(right.index)
    for f in ("nav","mdd","buys","sells","weight"):np.testing.assert_allclose(left[f],right[f],atol=1e-10,rtol=1e-10)
    if family()=="guard":
        c=d[d.rule.isin(["half_all","new_risk"])].set_index(["symbol","rule","mode"]).sort_index()
        r=pd.read_parquet(OUT/f"weighted_{tag}.parquet",filters=[("rule","in",["half_all","new_risk"])]).set_index(c.index.names).sort_index()
        for field in ("nav","mdd","buys","sells","weight"):np.testing.assert_allclose(c[field],r[field],atol=1e-10,rtol=1e-10)
    rows=summarize(d,tag,y,b,"observed")
    if tag!="lifetime":rows+=summarize(d,tag,y,b,"inception")
    print(tag,"fixed-size control matched",flush=True);return rows


def year(yr):
    stage=next(k for k,(a,b,_) in PERIODS.items() if k!="lifetime" and int(a)<=yr<=int(b[:4]))
    end=min(f"{yr}-12-31",PERIODS[stage][1])
    d=run(stage,str(yr),end,str(yr),quick=True)
    return summarize(d,str(yr),1 if yr<2026 else None,end,"inception")


def tests():
    jobs=[]
    for stage in ("main","extension"):
        a,b,y=PERIODS[stage];cal=pd.read_csv(HERE.parent/"market_reclaims/range_dates.csv")
        for exc in [*cal[cal.rule.eq("intraday")&cal.entry.between(a,b)].entry,*(["holidays"] if stage=="main" else [])]:
            jobs.append((stage,a,b,y,exc))
    def one(job):
        stage,a,b,y,exc=job;d=run(stage,a,b,stage+"_"+exc,quick=True,omit=exc)
        return [dict(omitted=exc,**r) for r in summarize(d,stage,y,b,"inception")]
    with ThreadPoolExecutor(max_workers=2) as pool:rows=[r for batch in pool.map(one,jobs) for r in batch]
    pd.DataFrame(rows).to_csv(HERE/f"{family()}_omissions.csv",index=False,encoding="utf-8-sig")
    rows=[]
    for c in (10000,30000,100000,500000):
        d=pd.read_parquet(OUT/f"{family()}_main.parquet") if c==100000 else run("main","2022","2025-12-31",f"capital_{c}",capital=c)
        rows.extend([dict(capital=c,**r) for r in summarize(d[d["mode"]==3],"main",4,"2025-12-31","inception")])
    pd.DataFrame(rows).to_csv(HERE/f"{family()}_capital.csv",index=False,encoding="utf-8-sig")


def main():
    (OUT/"weight_names.txt").write_text("\n".join(NAMES),encoding="ascii")
    if "--year" in sys.argv:
        with ThreadPoolExecutor(max_workers=2) as pool:rows=[r for g in pool.map(year,range(1997,2027)) for r in g]
        pd.DataFrame(rows).to_csv(HERE/f"{family()}_years.csv",index=False,encoding="utf-8-sig")
    elif "--tests" in sys.argv:tests()
    else:
        with ThreadPoolExecutor(max_workers=2) as pool:rows=[r for g in pool.map(regular,["main","early","extension","old","reserved","lifetime"]) for r in g]
        pd.DataFrame(rows).to_csv(HERE/f"{family()}_results.csv",index=False,encoding="utf-8-sig")


if __name__=="__main__":main()
