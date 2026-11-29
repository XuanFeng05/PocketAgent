"""Drop each period's best common entry, or best entry-year, then actually replay."""
from concurrent.futures import ThreadPoolExecutor
import subprocess
import numpy as np
import pandas as pd
from market import J,R,OUT,HERE
from old_data import HIST
from pairs import CASES
from run import describe


def main():
    windows={**CASES,"reserved":("1997","2003-12-31",7)};rows=[];all_events=[]
    def run(tag,skip):
        a,b,y=windows[tag];folder=HIST if tag=="old" else OUT/"reserved" if tag=="reserved" else J/"all"
        d=folder if tag in ("old","reserved") else OUT;prefix=OUT/f"focal_{tag}_{skip}"
        subprocess.run([str(R/"runtime_layer/tmp/universal_dual.exe"),str(folder),str(folder/"bars.bin"),str(d/"market.txt"),
                       str(d/"pair_days.txt"),a,b,str(prefix),skip],check=True)
        df=pd.read_csv(str(prefix)+"_stocks.csv")
        return df[df.rule.eq("pair_post10")&df.start_ready.eq(1)&df["mode"].eq(0)].copy(),prefix
    def group(tag):
        q,p=run(tag,"none")
        prev=pd.read_parquet(OUT/f"pair_{tag}.parquet")
        ref=prev[prev.rule.eq("pair_post10")&prev.start_ready.eq(1)&prev["mode"].eq(0)]
        np.testing.assert_allclose(q.nav,ref.nav,rtol=1e-13)
        log=pd.read_csv(str(p)+"_trades.csv");log=log[log.leg.isin(["post10","wash_target"])&log.symbol.isin(q.symbol)].sort_values(["symbol","leg","buy"])
        log["previous"]=log.groupby(["symbol","leg"]).gross_factor.transform(lambda x:x.cumprod().shift(fill_value=1.))
        log["pnl"]=.5*log.previous*(log.gross_factor-1)
        assert abs(log.pnl.sum()/len(q)-(q.nav.mean()-1))<1e-9
        f=log.groupby("buy").pnl.sum()/len(q);g=log.groupby(log.buy.str[:4]).pnl.sum()/len(q)
        out=[]
        for mode,skip in [("none","none"),("event",f.idxmax()),("year",g.idxmax())]:
            r=q if mode=="none" else run(tag,skip)[0]
            out.append(dict(period=tag,omit=mode,skipped=skip,n=len(r),positive=r.nav.gt(1+1e-10).sum(),negative=r.nav.lt(1-1e-10).sum(),
                flat=r.buys.eq(0).sum(),positive_rate=r.nav.gt(1+1e-10).mean(),median=r.nav.median()-1,median_mdd=r.mdd.median()))
        return out,[dict(period=tag,entry=k,contribution=v) for k,v in f.items()]
    with ThreadPoolExecutor(max_workers=3) as pool:
        for o,e in pool.map(group,["reserved","old","early","main","extension","continuous"]):rows+=o;all_events+=e
    pd.DataFrame(rows).to_csv(HERE/"primary_omission.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(all_events).to_csv(HERE/"primary_events.csv",index=False,encoding="utf-8-sig")
    print(pd.DataFrame(rows).query("period=='main' or period=='extension'").round(4).to_string(index=False))


if __name__=="__main__":main()
