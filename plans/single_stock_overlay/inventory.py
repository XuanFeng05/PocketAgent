from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import subprocess
from study import HERE,J,R,OUT,BASE,PERIODS
HIST=BASE/"historical"

def main():
    def run(item):
        period,(a,b,yrs)=item
        f=HIST if period=="old" else BASE/period if period in ("reserved","lifetime") else J/"all"
        sig=BASE if f==J/"all" else f
        path=OUT/f"inventory_{period}.csv"
        subprocess.run([str(R/"runtime_layer/tmp/inventory_rule.exe"),str(f),str(f/"bars.bin"),str(sig/"market.txt"),
                    str(sig/"pair_days.txt"),a,b,str(path)],check=True)
        df=pd.read_csv(path);df.to_parquet(OUT/f"inventory_{period}.parquet",index=False)
        old=pd.read_parquet(BASE/("lifetime_stocks.parquet" if period=="lifetime" else f"pair_{period}.parquet"))
        old=old[old.rule=="pair_post10"].set_index(["symbol","mode"])
        out=[]
        for (key,mode),g in df.groupby(["rule","mode"]):
            g=g.set_index("symbol");ref=old.xs(0 if mode>2 else mode,level="mode").loc[g.index]
            np.testing.assert_allclose(ref.nav,g.base,rtol=1e-11,atol=1e-11)
            z=g[g.ready==1];r=ref.loc[z.index]
            for style,nav,dd in [("standalone",z.nav,z.mdd),("mix25",z.mix,z.mix_dd)]:
                win=nav>1+1e-10;loss=nav<1-1e-10
                out.append(dict(period=period,rule=key,mode=mode,style=style,n=len(z),positive=int(win.sum()),negative=int(loss.sum()),
                       positive_rate=win.mean(),median=nav.median()-1,q10=nav.quantile(.1)-1,worst=nav.min()-1,
                       median_cagr=nav.median()**(1/yrs)-1 if yrs else None,median_mdd=dd.median(),q90_mdd=dd.quantile(.9),
                       joint_target=int(((nav**(1/yrs)>1.20)&(dd<=.15)).sum()) if yrs else None,
                       improved_both=int(((nav>r.nav+1e-10)&(dd<r.mdd-1e-10)).sum()),
                       rescued=int(((r.nav<1-1e-10)&win).sum()),lost=int(((r.nav>1+1e-10)&loss).sum()),
                       grid_fills_median=(z.buys+z.sells).median(),both_touched_median=z.both.median(),turn_median=z.turn.median()))
        return out
    with ThreadPoolExecutor(max_workers=2) as ex:out=[r for batch in ex.map(run,PERIODS.items()) for r in batch]
    d=pd.DataFrame(out);d.to_csv(HERE/"inventory_results.csv",index=False,encoding="utf-8-sig")
    print(d[(d.period=="main")&(d["mode"]==0)][["rule","style","positive_rate","median_cagr","median_mdd","grid_fills_median"]].round(4).to_string(index=False))

if __name__=="__main__":main()
