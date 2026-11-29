"""Funded accounts alongside the frozen low-complexity incumbent, with local-only detailed ledgers."""
from concurrent.futures import ThreadPoolExecutor
from tempfile import TemporaryDirectory
from pathlib import Path
import sys
import subprocess
import numpy as np
import pandas as pd
from shocks import HERE,OUT,R,J,BASE,STAGED,PRIOR,PREVIOUS,PERIODS,sources,lifetime_cagr,dump


def calendars():
    actual=pd.read_csv(HERE.parent/"staged_recovery/cluster_dates.csv").query("type=='recovery'").set_index("entry")
    for stage in ("main","old","reserved","lifetime"):
        _,_,clock=sources(stage)
        tape=pd.read_csv(PRIOR/f"failure_{clock}.txt",sep=" ")
        # The native ledger consumes the signal at the following open.
        count=tape.date.map(actual.same)
        tape["allocation"]=np.select([count.eq(0),count.eq(1),count.ge(2)],[1.,.5,.25],default=1.)
        tape.to_csv(OUT/f"calendar_{clock}.txt",sep=" ",index=False)


def replay(stage,a,b,label,mode="all",omit="none",capital=100000):
    f,m,clock=sources(stage);raw=J/"indicator_selection/raw_open.bin" if clock=="present" else PREVIOUS/f"raw_{clock}.bin"
    with TemporaryDirectory(dir=OUT) as folder:
        file=Path(folder)/"summary.csv"
        subprocess.run([str(R/"runtime_layer/tmp/impulse.exe"),str(f),str(m/"market.txt"),str(OUT/f"calendar_{clock}.txt"),
                        str(raw),str(OUT/f"{'intraday' if mode.startswith('intra') else 'anchor' if mode.startswith('anchor') else 'bits'}_{clock}.bin"),a,b,str(file),mode,omit,str(capital)],check=True)
        d=pd.read_csv(file,low_memory=False);d.to_parquet(OUT/f"{label}.parquet",index=False)
        tf=str(file)+".trades"
        if mode!="random":pd.read_csv(tf,low_memory=False).to_parquet(OUT/f"fills_{label}.parquet",index=False)
    return d


def stats(d,tag,y,end,sample):
    base=d[d.account.eq("base")].set_index(["symbol","mode"]);rows=[]
    selected=d[d.ready.eq(1) if sample=="inception" else d.quoted.gt(0)]
    for (r,acct,mode),g in selected.groupby(["rule","account","mode"]):
        z=g.set_index("symbol");ref=base.xs(mode,level=1).loc[z.index]
        rate=lifetime_cagr(z.nav,z.anchor,end) if tag=="lifetime" else z.nav**(1/y)-1 if y else None
        more=z.nav.gt(ref.nav+1e-10);less=z.mdd.lt(ref.mdd-1e-10)
        rows.append(dict(period=tag,rule=r,account=acct,mode=mode,sample=sample,n=len(z),positive=int(z.nav.gt(1+1e-10).sum()),never=int(z.buys.eq(0).sum()),
                    median=z.nav.median()-1,cagr=rate.median() if rate is not None else None,mdd=z.mdd.median(),dd15=int((z.mdd<=.15).sum()),
                    above20=int((rate>.2).sum()) if rate is not None else None,joint=int(((rate>.20)&(z.mdd<=.15)).sum()) if rate is not None else None,
                    added=z.added.median(),buys=z.buys.median(),opportunities=int(z.orders.sum()),marketable=int(z.marketable.sum()),fills=int(z.added.sum()),
                    weight=z.weight.mean(),q10=z.nav.quantile(.1)-1,worst=z.nav.min()-1,better=int(more.sum()),both=int((more&less).sum())))
    return rows


def check_incumbent(d,stage):
    old=pd.read_parquet(STAGED/f"cls_{stage}.parquet",filters=[("rule","==","cluster126")])
    z=d[d.account=="base"].set_index(["symbol","mode"]).sort_index()
    ref=old[old["mode"].isin(d["mode"].unique())].set_index(z.index.names).sort_index()
    assert ref.index.equals(z.index)
    for c in ("nav","mdd","ready","quoted","buys","sells","weight"):np.testing.assert_allclose(z[c],ref[c],atol=1e-10,rtol=1e-10)


def regular(tag,mode):
    a,b,y=PERIODS[tag];label=tag if mode=="all" else mode+"_"+tag
    d=replay(tag,a,b,label,mode);check_incumbent(d,tag)
    rows=stats(d,tag,y,b,"observed")
    if tag!="lifetime":rows+=stats(d,tag,y,b,"inception")
    print(label,len(d),flush=True);return rows


def annual(year,family=""):
    tag=next(t for t,(a,b,_) in PERIODS.items() if t!="lifetime" and int(a)<=year<=int(b[:4]))
    end=min(f"{year}-12-31",PERIODS[tag][1]);d=replay(tag,str(year),end,family+str(year),family+"quick")
    return stats(d,str(year),1 if year<2026 else None,end,"inception")


def main():
    family="intra_" if "--intra" in sys.argv else "anchor_" if "--anchor" in sys.argv else ""
    if "--annual" in sys.argv:
        with ThreadPoolExecutor(max_workers=2) as pool:rows=[r for g in pool.map(lambda year:annual(year,family),range(1997,2027)) for r in g]
        pd.DataFrame(rows).to_csv(HERE/f"{family}annual.csv",index=False,encoding="utf-8-sig")
    elif "--omit" in sys.argv:
        rows=[]
        for exc in ("2024","holidays"):
            d=replay("main","2022","2025-12-31",f"{family}minus_{exc}",family+"quick",exc)
            rows.extend([dict(omitted=exc,**r) for r in stats(d,"main",4,"2025-12-31","inception")])
        pd.DataFrame(rows).to_csv(HERE/f"{family}omissions.csv",index=False,encoding="utf-8-sig")
    else:
        mode="random" if "--random" in sys.argv else "intra" if "--intra" in sys.argv else "anchor" if "--anchor" in sys.argv else "all"
        if mode=="all":calendars()
        with ThreadPoolExecutor(max_workers=2) as pool:rows=[r for g in pool.map(lambda tag:regular(tag,mode),["main","early","old","reserved","extension","lifetime"]) for r in g]
        pd.DataFrame(rows).to_csv(HERE/{"all":"results.csv","random":"matched.csv","intra":"intraday_results.csv","anchor":"anchor_results.csv"}[mode],index=False,encoding="utf-8-sig")


if __name__=="__main__":main()
