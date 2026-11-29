from concurrent.futures import ThreadPoolExecutor
import sys
import numpy as np
import pandas as pd
from study_stage import HERE,OUT,PERIODS,summarize
from cluster_checks import NAMES,replay

MODES=("half","threeq","third","stock","market","exit","partial","stop","stop_exit","stop_partial")
PLANS=["full","cluster126","loss_condition","all75"]+[prefix+"_"+m for prefix in ("c","l") for m in MODES]


def prepare():
    for clock in ("present","old","reserved","lifetime"):
        d=pd.read_csv(OUT/f"history_{clock}.txt",sep=" ");pairs=[(i,k) for i,mask in enumerate(d["flags"]) for k in range(5) if mask&(1<<k)]
        old=np.fromfile(OUT/f"cls_{clock}.bin",dtype="<u2").reshape(len(pairs),len(NAMES))
        old=pd.DataFrame(old,columns=NAMES);k=np.array([k for _,k in pairs])
        cols=[old[s].to_numpy() for s in PLANS[:3]]+[np.where(k==3,3750,7500)]
        for key in PLANS[4:]:
            base=old["cluster126" if key.startswith("c_") else "loss_condition"].to_numpy().copy()
            if key.endswith("_half"):base[k==1]=5000
            if key.endswith("_threeq"):base[k==1]=7500
            cols.append(base)
        np.stack(cols,axis=1).astype("<u2").tofile(OUT/f"spring_{clock}.bin")
    (OUT/"spring_names.txt").write_text("\n".join(PLANS),encoding="ascii")


def regular(stage):
    a,b,y=PERIODS[stage];d=replay(stage,a,b,stage,seasonal=True)
    c=d[d.rule.isin(PLANS[:3])].set_index(["symbol","mode","rule"]).sort_index()
    ref=pd.read_parquet(OUT/f"cls_{stage}.parquet",filters=[("rule","in",PLANS[:3])]).set_index(c.index.names).sort_index()
    assert c.index.equals(ref.index)
    for f in ["nav","mdd","buys","sells","weight"]:np.testing.assert_allclose(c[f],ref[f],atol=1e-10,rtol=1e-10)
    rows=summarize(d,stage,y,b,"observed")
    if stage!="lifetime":rows+=summarize(d,stage,y,b,"inception")
    print(stage,"spring controls agree",flush=True);return rows


def year(y):
    stage=next(k for k,(a,b,_) in PERIODS.items() if k!="lifetime" and int(a)<=y<=int(b[:4]))
    end=min(f"{y}-12-31",PERIODS[stage][1]);d=replay(stage,str(y),end,str(y),quick=True,seasonal=True)
    return summarize(d,str(y),1 if y<2026 else None,end,"inception")


def tests():
    rows=[]
    for stage in ("main","extension"):
        a,b,y=PERIODS[stage];ref=pd.read_csv(HERE.parent/"market_reclaims/range_dates.csv")
        opts=[*ref[ref.rule.eq("intraday")&ref.entry.between(a,b)].entry,*(["holidays"] if stage=="main" else [])]
        for exc in opts:
            d=replay(stage,a,b,stage+exc,quick=True,omit=exc,seasonal=True)
            rows.extend([dict(omitted=exc,**r) for r in summarize(d,stage,y,b,"inception")])
    pd.DataFrame(rows).to_csv(HERE/"spring_omissions.csv",index=False,encoding="utf-8-sig")
    rows=[]
    for cap in (10000,30000,100000,500000):
        d=pd.read_parquet(OUT/"spring_main.parquet") if cap==100000 else replay("main","2022","2025-12-31",f"capital_{cap}",capital=cap,seasonal=True)
        rows.extend([dict(capital=cap,**r) for r in summarize(d[d["mode"]==3],"main",4,"2025-12-31","inception")])
    pd.DataFrame(rows).to_csv(HERE/"spring_capital.csv",index=False,encoding="utf-8-sig")


def main():
    if "--tests" in sys.argv:tests()
    elif "--year" in sys.argv:
        with ThreadPoolExecutor(max_workers=2) as pool:rows=[r for g in pool.map(year,range(1997,2027)) for r in g]
        pd.DataFrame(rows).to_csv(HERE/"spring_years.csv",index=False,encoding="utf-8-sig")
    else:
        prepare()
        with ThreadPoolExecutor(max_workers=2) as pool:rows=[r for g in pool.map(regular,["main","early","extension","old","reserved","lifetime"]) for r in g]
        pd.DataFrame(rows).to_csv(HERE/"spring_results.csv",index=False,encoding="utf-8-sig")


if __name__=="__main__":main()
