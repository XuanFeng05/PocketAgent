from concurrent.futures import ThreadPoolExecutor
import subprocess
import numpy as np
import pandas as pd

from study import HERE,OUT,R,J,BASE,PERIODS,lifetime_cagr
from old_data import HIST
from gap_stress import timeline,environment

def main():
    for tag,f in [("present",BASE),("old",HIST),("reserved",BASE/"reserved"),("lifetime",BASE/"lifetime")]:
        g=pd.read_csv(OUT/f"gap_schedule_{tag}.txt",sep=" ");b=pd.read_csv(OUT/f"before_{tag}.txt",sep=" ");ds=pd.DatetimeIndex(pd.to_datetime(g.date))
        pd.DataFrame(dict(date=g.date,base=g.spring,nat=timeline(ds,g,"nat_only",environment(ds,f)),advance=g.spring_national,prelast=b.nat_pre_both)).to_csv(OUT/f"combo_{tag}.txt",index=False,sep=" ")
    def run(item):
        stage,(a,b,yrs)=item;sp=stage in ("old","reserved","lifetime")
        f=HIST if stage=="old" else BASE/stage if sp else J/"all";sig=f if sp else BASE
        path=OUT/f"combo_{stage}"
        subprocess.run([str(R/"runtime_layer/tmp/stagger.exe"),str(f),str(f/"bars.bin"),str(sig/"market.txt"),str(OUT/f"combo_{stage if sp else 'present'}.txt"),
                        a,b,str(path),"none","--holiday"],check=True)
        d=pd.read_csv(str(path)+".csv",low_memory=False);d.to_parquet(str(path)+".parquet",index=False)
        orig=pd.read_parquet(OUT/f"before_{stage}.parquet");fixed=orig[orig.rule.eq("spring")&orig["style"].eq(1)].set_index(["symbol","mode"]).sort_index()
        for k,o in [("base_one","spring"),("advance_one","pre_nat"),("prelast_one","nat_pre_both")]:
            n=d[d.rule.eq(k)].set_index(["symbol","mode"]).sort_index();q=orig[orig.rule.eq(o)&orig["style"].eq(1)].set_index(["symbol","mode"]).sort_index()
            for col in ["nav","mdd","exposed"]:np.testing.assert_allclose(n[col],q[col],rtol=1e-11,atol=1e-11)
        out=[]
        for (k,m),g in d.groupby(["rule","mode"]):
            for label,z in [("inception",g[g.ready==1]),("all",g[g.quoted>0])]:
                z=z.set_index("symbol");c=fixed.xs(m,level=1).loc[z.index];pos=z.nav>1+1e-10;neg=z.nav<1-1e-10
                ann=z.nav**(1/yrs)-1 if yrs else pd.Series(np.nan,index=z.index)
                if stage=="lifetime":ann=lifetime_cagr(z.nav,z.anchor,b)
                out.append(dict(period=stage,rule=k,mode=m,sample=label,n=len(z),positive=int(pos.sum()),negative=int(neg.sum()),zero=z.orders.eq(0).sum(),
                           positive_rate=pos.mean(),median=z.nav.median()-1,median_cagr=ann.median() if ann.notna().any() else None,goals=int((ann.gt(.2)&z.mdd.le(.15)).sum()) if ann.notna().any() else None,
                           median_mdd=z.mdd.median(),q10=z.nav.quantile(.1)-1,worst=z.nav.min()-1,median_orders=z.orders.median(),
                           rescued=int((c.nav.lt(1-1e-10)&pos).sum()),lost=int((c.nav.gt(1+1e-10)&neg).sum())))
        return out
    with ThreadPoolExecutor(max_workers=2) as ex:allrows=[r for block in ex.map(run,PERIODS.items()) for r in block]
    d=pd.DataFrame(allrows);d.to_csv(HERE/"combined_results.csv",index=False,encoding="utf-8-sig")
    print(d.query("period=='main' and sample=='inception' and mode==0").nlargest(5,"positive_rate")[["rule","positive_rate","median_cagr","median_mdd"]].round(4).to_string(index=False))

if __name__=="__main__":main()
