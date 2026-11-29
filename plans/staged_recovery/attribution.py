from concurrent.futures import ThreadPoolExecutor
import subprocess
import numpy as np
import pandas as pd
from study_stage import HERE,OUT,PRIOR,PREVIOUS,J,PERIODS,sources,EXE
from spring_review import PLANS
from past_event import KINDS

SELECT=("full","cluster126","loss_condition","l_exit")


def run(tag):
    f,m,clock=sources(tag);a,b,_=PERIODS[tag];raw=J/"indicator_selection/raw_open.bin" if clock=="present" else PREVIOUS/f"raw_{clock}.bin"
    path=OUT/f"attribution_repeat_{tag}.csv";events=OUT/f"sources_{tag}.csv"
    subprocess.run([str(EXE),str(f),str(m/"market.txt"),str(PRIOR/f"failure_{clock}.txt"),str(raw),a,b,str(path),str(events),"quick","none",
                    str(OUT/f"history_{clock}.txt"),str(OUT/f"trace_{clock}.bin"),str(OUT/"trace_names.txt"),"spring"],check=True)
    actual=pd.read_csv(path,low_memory=False)
    d=pd.read_parquet(OUT/f"spring_{tag}.parquet",filters=[("mode","==",3),("rule","in",list(SELECT))])
    idx=["symbol","rule"];v=actual.set_index(idx).sort_index();ref=d.set_index(idx).sort_index()
    assert v.index.equals(ref.index)
    for field in ("nav","mdd","buys","sells","weight"):np.testing.assert_allclose(v[field],ref[field],atol=1e-10,rtol=1e-10)
    z=d.merge(pd.read_csv(events),on=idx,validate="one_to_one")
    np.testing.assert_allclose(z.draw,z.mdd,atol=1e-10,rtol=1e-10)
    np.testing.assert_allclose(z[list(KINDS)].sum(1),z.mdd,atol=1e-9,rtol=1e-10)
    z=z[z.quoted>0] if tag=="lifetime" else z[z.ready==1]
    rows=[];years=[]
    for key,g in z.groupby("rule"):
        h=g[g.mdd>1e-9];w=h[list(KINDS)].idxmax(1);count=pd.to_datetime(h.trough).dt.year.value_counts()
        for leg in KINDS:
            rows.append(dict(period=tag,rule=key,n=len(g),leg=leg,largest=int((w==leg).sum()),mean_contribution=g[leg].mean(),mean_dd=g.mdd.mean()))
        for year,n in count.items():years.append(dict(period=tag,rule=key,year=year,n=n))
    return rows,years


def main():
    (OUT/"trace_names.txt").write_text("\n".join(SELECT))
    for clock in ("present","old","reserved","lifetime"):
        d=np.fromfile(OUT/f"spring_{clock}.bin",dtype="<u2").reshape(-1,len(PLANS));d[:,[PLANS.index(k) for k in SELECT]].astype("<u2").tofile(OUT/f"trace_{clock}.bin")
    with ThreadPoolExecutor(max_workers=2) as pool:groups=list(pool.map(run,PERIODS))
    pd.DataFrame([r for g,_ in groups for r in g]).to_csv(HERE/"candidate_drawdowns.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame([r for _,g in groups for r in g]).to_csv(HERE/"candidate_troughs.csv",index=False,encoding="utf-8-sig")


if __name__=="__main__":main()
