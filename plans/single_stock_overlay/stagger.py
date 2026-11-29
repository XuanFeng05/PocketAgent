import numpy as np
import pandas as pd
import subprocess
from concurrent.futures import ThreadPoolExecutor
from study import HERE,OUT,BASE,J,R,PERIODS,loadpan
from old_data import HIST,load


def cal(folder,tag):
    p=pd.read_csv((folder or BASE)/"pair_days.txt",sep=" ")
    days=pd.DataFrame({"date":p.day,"fixed":p.ten,"five":p.five})
    for k,delay,duration in [("fifteen",0,15),("delayed",2,10)]:
        mask=np.zeros(len(p),bool)
        for t in np.flatnonzero(p.ten==1):mask[t+delay:t+delay+duration]=True
        days[k]=np.diff(np.r_[0,mask.astype(int)])
    days.to_csv(OUT/f"stagger_calendar_{tag}.txt",sep=" ",index=False)


def launch(stage,a,b,skip="none",label=None):
    sp=stage in ("old","reserved","lifetime");folder=HIST if stage=="old" else BASE/stage if sp else J/"all"
    inp=folder if sp else BASE;prefix=OUT/f"stagger_{stage}_{label or skip}"
    subprocess.run([str(R/"runtime_layer/tmp/stagger.exe"),str(folder),str(folder/"bars.bin"),str(inp/"market.txt"),
                    str(OUT/f"stagger_calendar_{stage if sp else 'present'}.txt"),a,b,str(prefix),skip],check=True)
    return prefix


def main():
    for tag,folder in [("old",HIST),("reserved",BASE/"reserved"),("lifetime",BASE/"lifetime"),("present",None)]:cal(folder,tag)
    def run(item):
        stage,(a,b,yrs)=item;prefix=launch(stage,a,b)
        d=pd.read_csv(str(prefix)+".csv",low_memory=False);d.to_parquet(OUT/f"stagger_{stage}.parquet",index=False)
        ref=d[d.rule=="fixed_one"].set_index(["symbol","mode"]).sort_index()
        original=pd.read_parquet(BASE/("lifetime_stocks.parquet" if stage=="lifetime" else f"pair_{stage}.parquet"))
        q=original[original.rule=="pair_post10"].set_index(["symbol","mode"]).sort_index()
        for key,other in [("nav","nav"),("mdd","mdd"),("exposed","exposed")]:np.testing.assert_allclose(ref[key],q[other],rtol=1e-12,atol=1e-12)
        rows=[]
        for (k,m),g in d.groupby(["rule","mode"]):
            for sample,z in [("inception",g[g.ready==1]),("all",g[g.quoted>0])]:
                z=z.set_index("symbol");base=q.xs(m,level="mode").loc[z.index];pos=z.nav.gt(1+1e-10);neg=z.nav.lt(1-1e-10)
                rows.append(dict(period=stage,rule=k,mode=m,sample=sample,n=len(z),positive=int(pos.sum()),negative=int(neg.sum()),
                     zero=int(z.orders.eq(0).sum()),positive_rate=pos.mean(),median=z.nav.median()-1,
                     median_cagr=z.nav.median()**(1/yrs)-1 if yrs else None,q10=z.nav.quantile(.1)-1,worst=z.nav.min()-1,
                     median_mdd=z.mdd.median(),q90_mdd=z.mdd.quantile(.9),orders_median=z.orders.median(),
                     rescued=int((base.nav.lt(1-1e-10)&pos).sum()),lost=int((base.nav.gt(1+1e-10)&neg).sum()),
                     joint_target=int(((z.nav**(1/yrs)>1.2)&(z.mdd<=.15)).sum()) if yrs else None))
        return rows
    with ThreadPoolExecutor(max_workers=2) as pool:rows=[r for block in pool.map(run,PERIODS.items()) for r in block]
    d=pd.DataFrame(rows);d.to_csv(HERE/"stagger_results.csv",index=False,encoding="utf-8-sig")
    print(d.query("period=='main' and mode==0 and sample=='inception'").nlargest(6,"positive_rate")[["rule","positive_rate","median","median_mdd","rescued","lost"]].round(4).to_string(index=False))

if __name__=="__main__":main()
