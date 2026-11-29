from concurrent.futures import ThreadPoolExecutor
import subprocess

import numpy as np
import pandas as pd

from peer_data import HERE,OUT,PREVIOUS,BASE,PERIODS,J,R,sources,dump
from study import lifetime_cagr


def job(spec):
    tag,label,a,b,omit,years=spec
    f,market,clock=sources(tag)
    raw=J/"indicator_selection/raw_open.bin" if clock=="present" else PREVIOUS/f"raw_{clock}.bin"
    path=OUT/f"leg_{label}.csv"
    subprocess.run([str(R/"runtime_layer/tmp/peer_size.exe"),str(f),str(market/"market.txt"),str(OUT/f"days_{clock}.txt"),
          str(raw),str(OUT/f"votes_{clock}.bin"),a,b,str(path),omit,"primary"],check=True)
    d=pd.read_csv(path,low_memory=False);d.to_parquet(OUT/f"leg_{label}.parquet",index=False)
    rows=[]
    for rule,v in d[d.ready==1].groupby("rule"):
        z=v.nav.clip(lower=0);annual=z**(1/years)-1 if years is not None else None
        rows.append(dict(case=label,rule=rule,n=len(z),positive=int((z>1+1e-10).sum()),positive_rate=(z>1+1e-10).mean(),
              median=z.median()-1,cagr=annual.median() if annual is not None else None,mdd=v.mdd.median(),
              above_dd15=int((v.mdd>.15).sum()),joint=int(((annual>.2)&(v.mdd<=.15)).sum()) if annual is not None else None,
              worst=z.min()-1,buys_median=v.buys.median()))
    return rows


def main():
    jobs=[]
    for y in range(1997,2027):
        k=next(k for k,(a,b,_) in PERIODS.items() if k!="lifetime" and int(a)<=y<=int(b[:4]))
        jobs.append((k,str(y),str(y),min(f"{y}-12-31",PERIODS[k][1]),"none",1 if y<2026 else None))
    for omit in ("none","omit_cny","omit_nat","omit_both","omit_entries"):
        jobs.append(("main",omit,"2022","2025-12-31",omit,4))
    with ThreadPoolExecutor(max_workers=2) as pool:rows=[r for block in pool.map(job,jobs) for r in block]
    x=pd.DataFrame(rows)
    x[x.case.str.isdigit()].to_csv(HERE/"leg_years.csv",index=False,encoding="utf-8-sig")
    x[~x.case.str.isdigit()].to_csv(HERE/"leg_omissions.csv",index=False,encoding="utf-8-sig")
    rows=[];examples=[];groups=[];paired=[];joint_sets={};available_sets={};win_sets={}
    methods=["three_quarters","holiday_full"]
    for tag,(_,b,y) in PERIODS.items():
        d=pd.read_parquet(OUT/f"size_{tag}.parquet")
        d=d[(d["mode"]==0)&(d.quoted.gt(0) if tag=="lifetime" else d.ready.eq(1))].copy()
        d["nav"]=d.nav.clip(lower=0)
        both=[d[d.rule==s].set_index("symbol") for s in methods]
        old,new=both
        observed_hold=pd.read_parquet(BASE/("lifetime_stocks.parquet" if tag=="lifetime" else tag+".parquet"),filters=[("mode","==",0),("rule","==","hold")]).set_index("symbol").loc[new.index]
        for label,reference in [("hold",observed_hold),("three_quarters",old)]:
            better=new.nav.gt(reference.nav+1e-10);smaller=new.mdd.lt(reference.mdd-1e-10)
            paired.append(dict(period=tag,reference=label,n=len(new),higher_return=int(better.sum()),
                               lower_drawdown=int(smaller.sum()),both=int((better&smaller).sum())))
        available_sets[tag]=set(new.index)
        for rule,g in zip(methods,both):
            growth=lifetime_cagr(g.nav,g.anchor,b) if tag=="lifetime" else g.nav**(1/y)-1 if y else None
            if growth is not None:joint_sets[(tag,rule)]=set(g.index[(growth>.2)&(g.mdd<=.15)])
            win_sets[(tag,rule)]=set(g.index[g.nav.gt(1+1e-10)])
            rows.append(dict(period=tag,rule=rule,n=len(g),positive=len(win_sets[(tag,rule)]),negative=g.nav.lt(1-1e-10).sum(),
                        no_entry=g.buys.eq(0).sum(),dd_above15=g.mdd.gt(.15).sum(),median=g.nav.median()-1,
                        cagr=growth.median() if growth is not None else None,mdd=g.mdd.median(),worst=g.nav.min()-1,
                        worst_dd=g.mdd.max(),joint=len(joint_sets[(tag,rule)]) if growth is not None else None))
        if tag=="main":
            for name in dict.fromkeys(["002290.SZ","688599.SH",new.nav.idxmin(),new[new.quoted==new.quoted.max()].nav.idxmin()]):
                examples.append(dict(symbol=name,quoted=new.at[name,"quoted"],net=new.at[name,"nav"]-1,mdd=new.at[name,"mdd"],
                        old=old.at[name,"nav"]-1,old_mdd=old.at[name,"mdd"],hold=observed_hold.at[name,"nav"]-1,buys=new.at[name,"buys"]))
    for tags in [("early","main"),("old","early","main"),("reserved","old","early","main"),("reserved","old","early","main","extension")]:
        names=set.intersection(*[available_sets[t] for t in tags])
        for s in methods:
            everyone=set.intersection(names,*[win_sets[(t,s)] for t in tags])
            joint=len(set.intersection(names,*[joint_sets[(t,s)] for t in tags])) if "extension" not in tags else None
            groups.append(dict(periods="/".join(tags),rule=s,n=len(names),all_profitable=len(everyone),joint_every_period=joint))
    for name,items in [("leg_periods",rows),("leg_examples",examples),("leg_consistency",groups),("leg_benchmarks",paired)]:
        pd.DataFrame(items).to_csv(HERE/f"{name}.csv",index=False,encoding="utf-8-sig")
    print("Checked 30 annual starts and four actual 2024 omission paths.")


if __name__=="__main__":main()
