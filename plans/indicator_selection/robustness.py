"""Post-observation stress testing with memberships fixed and competition order changed."""
import subprocess
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from data import HERE,J,OUT,R,loadpan
from evaluate import subset
from formation import schedules,neutral_order

EXE=R/"runtime_layer/tmp/selection_port.exe"


def run_all():
    sy,dates,_=loadpan("all");lists=schedules(sy)
    for seed in range(11):
        tie=neutral_order(sy,seed)
        with (OUT/f"tie_{seed}.txt").open("w") as f:
            for t,choices in lists.items():
                ids=choices[0]["low_vol"];ordered=ids[np.argsort(tie[ids])] if seed else ids
                for r in range(3):print(t,r,2,len(ids),*ordered,file=f)
    def replay(case):
        label,seed=case;a,b=("2014-01-01","2021-12-31") if label=="early" else ("2022-01-01","2026-11-27")
        name=f"tie_{label}_{seed}"
        subprocess.run([str(EXE),str(J),a,b,name,"--priority",str(OUT/f"tie_{seed}.txt")],check=True)
        df=pd.read_csv(OUT/f"{name}_curve.csv");rows=[]
        if seed==0:
            original=pd.read_csv(OUT/f"{label}_curve.csv")
            common=np.intersect1d(df.policy.unique(),original.policy.unique())
            keys=["policy","date"]
            pd.testing.assert_frame_equal(df[df.policy.isin(common)].sort_values(keys).reset_index(drop=True),
                      original[original.policy.isin(common)].sort_values(keys).reset_index(drop=True),check_exact=True)
        for key,g in df.groupby("policy"):
            w=[("early",a,b,8)] if label=="early" else [("main",a,"2025-12-31",4),("extension","2026",b,None)]
            for period,start,end,years in w:
                rows.append(dict(period=period,seed=seed,policy=key,**subset(g,start,end,years)))
        return rows
    with ThreadPoolExecutor(max_workers=3) as pool:
        rows=[r for v in pool.map(replay,[(x,k) for x in ["early","main"] for k in range(11)]) for r in v]
    detail=pd.DataFrame(rows);detail.to_csv(HERE/"priority_stress.csv",index=False,encoding="utf-8-sig")
    # This is an explicit post-hoc addition to the candidate set, evaluated with real switching.
    orig=pd.read_csv(OUT/"continuous_curve.csv")
    from data import RULES
    from formation import SELECTORS
    keys=[f"{r}/{s}/{o}/10" for r in RULES for s in SELECTORS for o in ("plain","combined")]+["macd/low_vol/weekly/10"]
    groups={k:g for k,g in orig[orig.policy.isin(keys)].groupby("policy")}
    expanded=[]
    for yr in range(2017,2027):
        perf=[(k,subset(g,f"{yr-3}-01-01",f"{yr-1}-12-31",3)) for k,g in groups.items()]
        perf.sort(key=lambda x:(-x[1]["cagr"],x[0]))
        for pol in ("strict","highest"):
            match=next(((k,m) for k,m in perf if pol=="highest" or m["passed"]),(None,None))
            expanded.append(dict(policy=pol,year=yr,choice=match[0] or "cash"))
    choices=pd.DataFrame(expanded);choices.to_csv(HERE/"expanded_choices.csv",index=False,encoding="utf-8-sig")
    choices.to_csv(OUT/"expanded_choices.txt",sep=" ",index=False,header=False)
    follow=[]
    for label,start in [("all","2017-01-01"),("main","2022-01-01")]:
        prefix="expanded_"+label
        subprocess.run([str(EXE),str(J),start,"2026-11-27",prefix,str(OUT/"expanded_choices.txt")],check=True)
        g=pd.read_csv(OUT/f"{prefix}_curve.csv")
        for strategy,sub in g.groupby("policy"):
            spans=[("full",start,"2026-11-27",(pd.Timestamp("2026-11-27")-pd.Timestamp(start)).days/365.2425)] if label=="all" else [
                    ("main",start,"2025-12-31",4),("extension","2026","2026-11-27",None)]
            for period,a,b,y in spans:follow.append(dict(period=period,policy=strategy,**subset(sub,a,b,y)))
    pd.DataFrame(follow).to_csv(HERE/"expanded_walk.csv",index=False,encoding="utf-8-sig")
    print(detail[detail.policy.eq("macd/low_vol/weekly/10")&detail.period.eq("main")][["seed","cagr","mdd"]].round(4).to_string(index=False))


if __name__=="__main__":run_all()
