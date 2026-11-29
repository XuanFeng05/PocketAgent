from concurrent.futures import ThreadPoolExecutor
import subprocess
import numpy as np
import pandas as pd
from peer_data import HERE,OUT,PREVIOUS,PERIODS,R,J,sources
from study import lifetime_cagr


def run(tag):
    a,b,y=PERIODS[tag];folder,market,clock=sources(tag)
    raw=J/"indicator_selection/raw_open.bin" if clock=="present" else PREVIOUS/f"raw_{clock}.bin"
    path=OUT/f"price_{tag}.csv"
    subprocess.run([str(R/"runtime_layer/tmp/peer_price.exe"),str(folder),str(market/"market.txt"),str(OUT/f"days_{clock}.txt"),
                    str(raw),a,b,str(path)],check=True)
    d=pd.read_csv(path,low_memory=False);d.to_parquet(OUT/f"price_{tag}.parquet",index=False)
    baseline=pd.read_parquet(OUT/f"size_{tag}.parquet",filters=[("rule","==","holiday_full")]).set_index(["symbol","mode"]).sort_index()
    ctrl=d[d.rule=="unchanged"].set_index(["symbol","mode"]).sort_index()
    for col in ("nav","mdd","buys","sells","weight"):np.testing.assert_allclose(baseline[col],ctrl[col],atol=1e-10,rtol=1e-10)
    rows=[];cases=[]
    for (rule,mode),g in d.groupby(["rule","mode"]):
        z=g[g.quoted.gt(0) if tag=="lifetime" else g.ready.eq(1)].set_index("symbol")
        ref=ctrl.xs(mode,level=1).loc[z.index]
        ann=lifetime_cagr(z.nav,z.anchor,b) if tag=="lifetime" else z.nav**(1/y)-1 if y else None
        rows.append(dict(period=tag,rule=rule,mode=mode,n=len(z),positive=int(z.nav.gt(1+1e-10).sum()),zero=z.buys.eq(0).sum(),
                         median=z.nav.median()-1,cagr=ann.median() if ann is not None else None,mdd=z.mdd.median(),
                         dd_over15=int(z.mdd.gt(.15).sum()),joint=int((ann.gt(.2)&z.mdd.le(.15)).sum()) if ann is not None else None,
                         worst=z.nav.min()-1,worst_name=z.nav.idxmin(),tail_1pct=z.nav.quantile(.01)-1,loss50=int(z.nav.lt(.5).sum()),
                         dd50=z.mdd.gt(.5).sum(),changed=int((z.nav-ref.nav).abs().gt(1e-9).sum()),improved=int(z.nav.gt(ref.nav+1e-9).sum()),
                         worsened=int(z.nav.lt(ref.nav-1e-9).sum())))
        if tag in ("main","lifetime") and mode in (0,3):
            for name in sorted({"000587.SZ","002290.SZ",z.nav.idxmin(),ref.nav.idxmin()}):
                cases.append(dict(period=tag,mode=mode,rule=rule,symbol=name,net=z.at[name,"nav"]-1,
                                  mdd=z.at[name,"mdd"],buys=z.at[name,"buys"],sells=z.at[name,"sells"]))
    return rows,cases


def main():
    with ThreadPoolExecutor(max_workers=2) as pool:groups=list(pool.map(run,["main","early","old","reserved","extension","lifetime"]))
    pd.DataFrame([r for g,_ in groups for r in g]).to_csv(HERE/"price_results.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame([r for _,g in groups for r in g]).to_csv(HERE/"price_cases.csv",index=False,encoding="utf-8-sig")


if __name__=="__main__":main()
