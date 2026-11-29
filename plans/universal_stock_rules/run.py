"""Fresh-cash stock accounts, through different market regimes."""
from concurrent.futures import ThreadPoolExecutor
import subprocess
import numpy as np
import pandas as pd
from market import HERE,J,OUT,R,loadpan,dump

WINDOWS={"early":("2014-01-02","2021-12-31",8),"main":("2022-01-04","2025-12-31",4),
         "extension":("2026-01-05","2026-11-27",None),"continuous":("2014-01-02","2026-11-27",12.91),
         "screen":("2025-11-28","2026-11-27",1)}


def execute(name,a,b,exe="universal_rules",source=None):
    folder,bar,cal=source or (J/"all",J/"all/bars.bin",OUT/"market.txt")
    pre=name if exe=="universal_rules" else name+"_"+exe
    output=OUT/(pre+"_stocks.csv")
    subprocess.run([str(R/f"runtime_layer/tmp/{exe}.exe"),str(folder),str(bar),str(cal),a,b,str(output)],check=True)
    d=pd.read_csv(output)
    assert not d.duplicated(["symbol","rule","mode"]).any()
    assert d.nav.ge(0).all() and d.mdd.between(0,1+1e-10).all()
    d.to_parquet(OUT/(pre+".parquet"),index=False)
    return d


def describe(g,yrs):
    r=g.nav-1;active=g.buys>0
    annual=g.nav**(1/yrs)-1 if yrs else g.nav*np.nan
    win=r>1e-10;loss=r< -1e-10
    return dict(n=len(g),active=int(active.sum()),zero_trades=int((~active).sum()),positive=int(win.sum()),negative=int(loss.sum()),
       flat_active=int((active&~win&~loss).sum()),positive_rate=win.mean(),active_positive=win.sum()/max(1,active.sum()),
       median=r.median(),q10=r.quantile(.10),q25=r.quantile(.25),q90=r.quantile(.90),worst=r.min(),mean=r.mean(),
       median_cagr=annual.median() if yrs else None,median_mdd=g.mdd.median(),q90_mdd=g.mdd.quantile(.90),worst_mdd=g.mdd.max(),
       loss_gt15=(r<-.15).sum(),dd_gt15=g.mdd.gt(.15).sum(),annual20_dd15=int(((annual>.2)&(g.mdd<=.15)).sum()) if yrs else None,
       beats_own_hold=(g.nav>g.hold_nav+1e-10).mean(),buys_median=g.buys.median(),exposure_days_median=g.exposed.median())


def tables(d,tag,yrs):
    rows=[];h=d[d.rule=="hold"].set_index(["symbol","mode"]).nav.rename("hold_nav")
    d=d.join(h,on=["symbol","mode"])
    for (name,mode),g in d.groupby(["rule","mode"]):
        for sample,z in [("observed",g[g.quoted>0]),("inception",g[g.start_ready==1])]:
            if len(z):
                rows.append(dict(period=tag,rule=name,mode=mode,sample=sample,**describe(z,yrs)))
    return rows


def main():
    def run(item):
        name,(a,b,years)=item;d=execute(name,a,b)
        return tables(d,name,years)
    with ThreadPoolExecutor(max_workers=2) as pool:rows=[row for group in pool.map(run,WINDOWS.items()) for row in group]
    res=pd.DataFrame(rows);res.to_csv(HERE/"summary.csv",index=False,encoding="utf-8-sig")
    for era in ["early","main","extension","continuous"]:
        q=res[(res.period==era)&(res["mode"]==0)&(res["sample"]=="inception")]
        print(era,q.nlargest(6,"positive_rate")[["rule","n","positive_rate","active_positive","zero_trades","median","q10","median_mdd"]].round(3).to_string(index=False),flush=True)


if __name__=="__main__":main()
