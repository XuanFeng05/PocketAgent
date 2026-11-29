"""Run the registered one-stock, one-wallet risk budgets and compare against same-name controls."""
from concurrent.futures import ThreadPoolExecutor
import subprocess
import sys
import numpy as np
import pandas as pd
from study import HERE,J,R,BASE,OUT,PERIODS,loadpan,lifetime_cagr
from old_data import HIST,load
from data import DATA
from gap_stress import timeline,environment


def inputs(key,folder):
    sy,ds,p=load(folder) if folder is not None else loadpan("all")
    sig=folder or BASE
    cal=pd.read_csv(OUT/f"gap_schedule_{key}.txt",sep=" ")
    guard=environment(ds,sig)
    schedules={"date":cal.date,**{k:timeline(ds,cal,k,guard) for k in ("base","pre_nat","nat_only","guard")}}
    before=pd.read_csv(OUT/f"before_{key}.txt",sep=" ")
    assert before.date.equals(cal.date)
    schedules["prelast"]=before.nat_pre_both
    pd.DataFrame(schedules).to_csv(OUT/f"budget_{key}.txt",sep=" ",index=False)
    if folder is None:return
    path=OUT/f"raw_{key}.bin"
    manifest=pd.read_csv(J/"universe.csv").set_index("symbol")
    matrix=np.memmap(path,mode="w+",dtype="<f8",shape=(len(ds),len(sy)))
    for i,s in enumerate(sy):
        frame=pd.read_parquet(DATA/manifest.at[s,"source"],columns=["datetime","open"])
        matrix[:,i]=frame.set_index("datetime").open.reindex(ds).to_numpy()
    matrix.flush()


def main():
    cached="--cached" in sys.argv
    if not cached:
        for key,folder in [("present",None),("old",HIST),("reserved",BASE/"reserved"),("lifetime",BASE/"lifetime")]:inputs(key,folder)
    def run(item):
        tag,(a,b,y)=item;special=tag in ("old","reserved","lifetime");key=tag if special else "present"
        folder=HIST if tag=="old" else BASE/tag if special else J/"all";sig=folder if special else BASE
        raw=OUT/f"raw_{tag}.bin" if special else J/"indicator_selection/raw_open.bin"
        path=OUT/f"budget_{tag}.csv"
        parquet=OUT/f"budget_{tag}.parquet"
        if cached:
            d=pd.read_parquet(parquet)
        else:
            subprocess.run([str(R/"runtime_layer/tmp/event_budget.exe"),str(folder),str(folder/"bars.bin"),str(sig/"market.txt"),
                            str(OUT/f"budget_{key}.txt"),str(raw),a,b,str(path)],check=True)
            d=pd.read_csv(path,low_memory=False);d.to_parquet(parquet,index=False)
        orig=pd.read_parquet(BASE/("lifetime_stocks.parquet" if tag=="lifetime" else f"wallet_{tag}.parquet"))
        orig=orig[orig.rule.eq("post10_wallet")].set_index(["symbol","mode"]).sort_index()
        ctrl=d[(d.rule=="base")&(d.sizing=="full")&(d["mode"]<3)].set_index(["symbol","mode"]).sort_index()
        for field in ["nav","mdd","buys","sells"]:np.testing.assert_allclose(ctrl[field],orig[field],rtol=1e-9,atol=1e-10)
        baseline=pd.read_parquet(BASE/("lifetime_stocks.parquet" if tag=="lifetime" else f"pair_{tag}.parquet"))
        baseline=baseline[baseline.rule=="pair_post10"].set_index(["symbol","mode"])
        rows=[]
        for (rule,size,mode),g in d.groupby(["rule","sizing","mode"]):
            for sample,z in [("inception",g[g.ready==1]),("all",g[g.quoted>0])]:
                z=z.set_index("symbol");q=baseline.xs(min(mode,2),level=1).loc[z.index]
                ann=z.nav**(1/y)-1 if y else pd.Series(np.nan,index=z.index)
                if tag=="lifetime":ann=lifetime_cagr(z.nav,z.anchor,b)
                win=z.nav.gt(1+1e-10);loss=z.nav.lt(1-1e-10)
                rows.append(dict(period=tag,rule=rule,sizing=size,mode=mode,sample=sample,n=len(z),positive=int(win.sum()),negative=int(loss.sum()),
                   never=int(z.buys.eq(0).sum()),positive_rate=win.mean(),median=z.nav.median()-1,median_cagr=ann.median() if ann.notna().any() else None,
                   q10=z.nav.quantile(.1)-1,worst=z.nav.min()-1,median_mdd=z.mdd.median(),q90_mdd=z.mdd.quantile(.9),worst_mdd=z.mdd.max(),
                   good_dd15=int((win&z.mdd.le(.15)).sum()),joint_target=int((ann.gt(.20)&z.mdd.le(.15)).sum()) if ann.notna().any() else None,
                   rescued=int((q.nav.lt(1-1e-10)&win).sum()),lost=int((q.nav.gt(1+1e-10)&loss).sum()),weight=z.weight.mean(),
                   both_better=int(((z.nav>q.nav+1e-10)&(z.mdd<q.mdd-1e-10)).sum()),
                   median_buys=z.buys.median(),median_fees=z.fees.median()))
        print(tag,len(d),flush=True);return rows
    with ThreadPoolExecutor(max_workers=2) as ex:rows=[r for group in ex.map(run,PERIODS.items()) for r in group]
    s=pd.DataFrame(rows);s.to_csv(HERE/"budget_results.csv",index=False,encoding="utf-8-sig")
    print(s.query("period=='main' and mode==0 and sample=='inception' and median_mdd<=.15").nlargest(6,"median_cagr")[["rule","sizing","positive_rate","median_cagr","median_mdd"]].round(4).to_string(index=False))


if __name__=="__main__":main()
