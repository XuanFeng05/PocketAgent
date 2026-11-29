"""Exogenous calendar closures and holiday-specific controls; the entry day is never chosen with its price."""
import numpy as np
import pandas as pd
from concurrent.futures import ThreadPoolExecutor
import subprocess
from study import HERE,OUT,BASE,J,R,PERIODS,loadpan
from old_data import HIST,load

def calendar(folder,dates):
    spring=pd.read_csv((BASE if folder is None else folder)/"pair_days.txt",sep=" ").ten.to_numpy()
    gaps=pd.Series(dates).diff().dt.days.fillna(0).to_numpy()-1
    months=dates.month.to_numpy();days=dates.day.to_numpy()
    def crosses(m,i):
        h=pd.Timestamp(year=dates[i].year,month=m,day=1)
        return bool(i>0 and dates[i-1]<h<=dates[i] and gaps[i]>=3)
    national=np.array([crosses(10,i) for i in range(len(dates))]);may=np.array([crosses(5,i) for i in range(len(dates))])
    clocks={"long":gaps>=5,"verylong":gaps>=7,"shortgap":(gaps>=3)&(gaps<=4),
            "national":national,"may":may,"non_spring_long":(gaps>=5)&(spring!=1),
            "spring_national":(spring==1)|national,"spring_may":(spring==1)|may,
            "three_holidays":(spring==1)|may|national}
    data={"date":dates.strftime("%Y-%m-%d"),"spring":spring}
    for name,entry in clocks.items():
        for duration in (5,10):
            mask=np.zeros(len(dates),bool)
            for i in np.flatnonzero(entry):mask[i:i+duration]=True
            data[f"{name}{duration}"]=np.diff(np.r_[0,mask.astype(int)])
    return pd.DataFrame(data)

def main():
    for key,folder in [("present",None),("old",HIST),("reserved",BASE/"reserved"),("lifetime",BASE/"lifetime")]:
        names,dates,_=load(folder) if folder is not None else loadpan("all")
        c=calendar(folder,dates);c.to_csv(OUT/f"hol_{key}.txt",sep=" ",index=False)
    def run(item):
        stage,(start,end,years)=item
        special=stage in ("reserved","old","lifetime")
        folder=HIST if stage=="old" else BASE/stage if special else J/"all"
        sig=folder if special else BASE
        path=OUT/f"hol_{stage}_stocks.csv"
        subprocess.run([str(R/"runtime_layer/tmp/reopen_rule.exe"),str(folder),str(folder/"bars.bin"),str(sig/"market.txt"),
                     str(OUT/("hol_"+(stage if special else "present")+".txt")),start,end,str(path)],check=True)
        df=pd.read_csv(path,low_memory=False);df.to_parquet(OUT/f"hol_{stage}.parquet",index=False)
        ref=pd.read_parquet(BASE/("lifetime_stocks.parquet" if stage=="lifetime" else f"pair_{stage}.parquet"))
        original=ref[ref.rule=="pair_post10"].set_index(["symbol","mode"]).sort_index()
        copy=df[(df.rule=="spring")&(df["style"]==1)].set_index(["symbol","mode"]).sort_index()
        for field in ["nav","mdd","exposed"]:np.testing.assert_allclose(original[field],copy[field],rtol=1e-11,atol=1e-11)
        out=[]
        for (r,style,mode),g in df.groupby(["rule","style","mode"]):
            for sample,z in [("inception",g[g.ready==1]),("observed",g[g.quoted>0])]:
                z=z.set_index("symbol");h=original.xs(mode,level=1).loc[z.index]
                pos=z.nav>1+1e-10;neg=z.nav<1-1e-10
                out.append(dict(period=stage,rule=r,style=style,mode=mode,sample=sample,n=len(z),positive=int(pos.sum()),negative=int(neg.sum()),
                          never=int((z.orders==0).sum()),positive_rate=pos.mean(),median=z.nav.median()-1,q10=z.nav.quantile(.1)-1,
                          worst=z.nav.min()-1,median_cagr=z.nav.median()**(1/years)-1 if years else None,median_mdd=z.mdd.median(),
                          q90_mdd=z.mdd.quantile(.9),orders_median=z.orders.median(),rescued=int(((h.nav<1-1e-10)&pos).sum()),
                          lost=int(((h.nav>1+1e-10)&neg).sum()),goals=int(((z.nav**(1/years)>1.20)&(z.mdd<=.15)).sum()) if years else None))
        return out
    with ThreadPoolExecutor(max_workers=2) as ex:rows=[r for group in ex.map(run,PERIODS.items()) for r in group]
    d=pd.DataFrame(rows);d.to_csv(HERE/"reopen_results.csv",index=False,encoding="utf-8-sig")
    print(d[(d.period=="main")&(d["mode"]==0)&(d["sample"]=="inception")&(d["style"]==1)].nlargest(8,"positive_rate")[["rule","positive_rate","median_cagr","median_mdd"]].round(4).to_string(index=False))

if __name__=="__main__":main()
