"""Funded size permutations, separate stress counts, recovery resets, and exact maximum drawdown attribution."""
from concurrent.futures import ThreadPoolExecutor
from bisect import bisect_left
import subprocess
import sys
import numpy as np
import pandas as pd
from past_event import dates_for,KINDS
from study_stage import HERE,OUT,PRIOR,PREVIOUS,BASE,J,PERIODS,sources,EXE,summarize,dump


NAMES=("full","cluster126","separate","together","panic_only","reverse_separate","loss_condition","reset_high","reset_rally")
REPS=48


def prepare():
    sched=pd.read_csv(PRIOR/"failure_lifetime.txt",sep=" ");idx=sched["index"].to_numpy()
    ds,fl=dates_for("lifetime");events={k:np.flatnonzero(fl[:,k]) for k in range(5)}
    history=pd.read_csv(HERE/"event_history.csv",parse_dates=["mature"])
    history=history[history.group==0]
    def count(arr,t):return bisect_left(arr,t)-bisect_left(arr,t-126)
    def scale(c):return (1.,.5,.25)[min(c,2)]
    recovery=events[4]
    actual=np.array([scale(count(recovery,t)) for t in recovery])
    shuffled=np.zeros((len(ds),REPS))
    for seed in range(REPS):
        rng=np.random.default_rng([73509,seed])
        for year in sorted(set(ds.year[recovery])):
            ix=np.flatnonzero(ds.year[recovery]==year)
            shuffled[recovery[ix],seed]=rng.permutation(actual[ix])
            np.testing.assert_array_equal(np.sort(shuffled[recovery[ix],seed]),np.sort(actual[ix]))
    union=np.union1d(events[3],recovery)
    reset={}
    for typ in ("high","rally"):
        for k in (3,4):
            active=[];last=-1
            for t in events[k]:
                active=[d for d in active if t-d<=126]
                if active:
                    threshold=(np.max(idx[max(0,last-61):last-1]) if typ=="high" else idx[active[0]-1]*1.10)
                    if np.max(idx[last:t])>=threshold:active=[]
                reset[(typ,k,t)]=len(active);active.append(t);last=t
    rows=[]
    for stage in ("reserved","old","main","lifetime"):
        f,_,clock=sources(stage);days,flags=dates_for(stage)
        with (OUT/f"cls_{clock}.bin").open("wb") as file,(OUT/f"perm_{clock}.bin").open("wb") as null:
            for i,k in zip(*np.where(flags)):
                t=ds.get_loc(days[i])
                if t<2:continue
                base=.5 if k==3 else 1.;c=count(events[k],t);total=count(union,t)
                r=scale(c)
                mature=history[(history.kind==KINDS[k])&(history.mature<ds[t])].tail(4)
                failed=len(mature)==4 and (mature["median"]<=0).sum()>=2
                # A noncanonical entry from an independent archive can use the past known count.
                h=reset.get(("high",k,t),c);a=reset.get(("rally",k,t),c)
                values=[base,base*(r if k==4 else 1),base*(r if k>=3 else 1),base*(scale(total) if k>=3 else 1),
                        base*(r if k==3 else 1),base*((.25,.5,1.)[min(c,2)] if k>=3 else 1),
                        base*(r if k>=3 and failed else 1),base*(scale(h) if k>=3 else 1),base*(scale(a) if k>=3 else 1)]
                np.rint(np.array(values)*1e4).astype("<u2").tofile(file)
                vals=shuffled[t] if k==4 else np.full(REPS,base)
                np.rint(vals*1e4).astype("<u2").tofile(null)
                if stage=="lifetime":rows.append(dict(entry=str(ds[t].date()),type=KINDS[k],same=c,all_shocks=total,reset_high=h,reset_rally=a,negative_recent=failed))
    (OUT/"cls_names.txt").write_text("\n".join(NAMES),encoding="ascii")
    (OUT/"perm_names.txt").write_text("\n".join(f"draw{s}" for s in range(REPS)),encoding="ascii")
    pd.DataFrame(rows).to_csv(HERE/"cluster_dates.csv",index=False,encoding="utf-8-sig")
    uniq={}
    for tag,(a,b,_) in PERIODS.items():
        relevant=recovery[(ds[recovery]>=pd.Timestamp(a))&(ds[recovery]<=pd.Timestamp(b))]
        uniq[tag]=dict(events=len(relevant),different=np.unique(shuffled[relevant].T,axis=0).shape[0])
    dump(HERE/"permutation_dates.json",uniq)


def replay(stage,a,b,label,quick=False,omit="none",perms=False,capital=100000,seasonal=False):
    f,m,clock=sources(stage);raw=J/"indicator_selection/raw_open.bin" if clock=="present" else PREVIOUS/f"raw_{clock}.bin"
    key="spring" if seasonal else "perm" if perms else "cls";path=OUT/f"{key}_{label}.csv";trace=OUT/f"attribution_{key}_{label}.csv"
    subprocess.run([str(EXE),str(f),str(m/"market.txt"),str(PRIOR/f"failure_{clock}.txt"),str(raw),a,b,str(path),str(trace),
        "quick" if quick else str(capital),omit,str(OUT/f"history_{clock}.txt"),str(OUT/f"{key}_{clock}.bin"),str(OUT/f"{key}_names.txt"),"spring" if seasonal else "shared"],check=True)
    data=pd.read_csv(path,low_memory=False);data.to_parquet(OUT/f"{key}_{label}.parquet",index=False)
    return data


def run(stage,perms):
    a,b,y=PERIODS[stage];d=replay(stage,a,b,stage,quick=perms,perms=perms)
    if perms:
        # Add the true, funded full benchmark for the existing summary function.
        ref=pd.read_parquet(OUT/f"cls_{stage}.parquet",filters=[("rule","==","full"),("mode","==",3)])
        d=pd.concat([ref,d],ignore_index=True)
        return [r for r in summarize(d,stage,y,b,"observed" if stage=="lifetime" else "inception") if r["rule"]!="full"],[],[]
    old=pd.read_parquet(OUT/f"freq_{stage}.parquet",filters=[("rule","in",["full","cluster126"])]).set_index(["symbol","rule","mode"]).sort_index()
    z=d[d.rule.isin(["full","cluster126"])].set_index(old.index.names).sort_index()
    for field in ("nav","mdd","buys","sells","weight"):np.testing.assert_allclose(old[field],z[field],atol=1e-10,rtol=1e-10)
    diag=pd.read_csv(OUT/f"attribution_cls_{stage}.csv")
    z=d[d["mode"]==3].merge(diag,on=["symbol","rule"],validate="one_to_one")
    np.testing.assert_allclose(z.draw,z.mdd,atol=1e-10,rtol=1e-10)
    np.testing.assert_allclose(z[list(KINDS)].sum(axis=1),z.mdd,atol=1e-9,rtol=1e-10)
    z=z[z.quoted>0] if stage=="lifetime" else z[z.ready==1]
    attr=[];year_freq=[]
    for name,g in z.groupby("rule"):
        dd=g[g.mdd>1e-9]
        rank=dd[list(KINDS)].idxmax(axis=1);yr=pd.to_datetime(dd.trough).dt.year.value_counts()
        for k in KINDS:attr.append(dict(period=stage,rule=name,leg=k,n=len(g),with_dd=len(dd),
              largest_leg=int((rank==k).sum()),mean_contribution=g[k].mean(),mean_dd=g.mdd.mean(),median_contribution=g[k].median()))
        for year,count in yr.items():year_freq.append(dict(period=stage,rule=name,trough_year=year,stocks=count))
    rows=summarize(d,stage,y,b,"observed")
    if stage!="lifetime":rows+=summarize(d,stage,y,b,"inception")
    print(stage,"drawdowns reconcile",flush=True)
    return rows,attr,year_freq


def year(y):
    stage=next(k for k,(a,b,_) in PERIODS.items() if k!="lifetime" and int(a)<=y<=int(b[:4]))
    end=min(f"{y}-12-31",PERIODS[stage][1]);d=replay(stage,str(y),end,str(y),quick=True)
    return summarize(d,str(y),1 if y<2026 else None,end,"inception")


def tests():
    rows=[]
    for stage in ("main","extension"):
        a,b,y=PERIODS[stage];ref=pd.read_csv(HERE.parent/"market_reclaims/range_dates.csv")
        opts=[*ref[ref.rule.eq("intraday")&ref.entry.between(a,b)].entry,*(["holidays"] if stage=="main" else [])]
        for exc in opts:
            d=replay(stage,a,b,stage+exc,quick=True,omit=exc)
            rows.extend([dict(omitted=exc,**r) for r in summarize(d,stage,y,b,"inception")])
    pd.DataFrame(rows).to_csv(HERE/"cluster_omissions.csv",index=False,encoding="utf-8-sig")
    rows=[]
    for c in (10000,30000,100000,500000):
        d=pd.read_parquet(OUT/"cls_main.parquet") if c==100000 else replay("main","2022","2025-12-31",f"capital_{c}",capital=c)
        rows.extend([dict(capital=c,**r) for r in summarize(d[d["mode"]==3],"main",4,"2025-12-31","inception")])
    pd.DataFrame(rows).to_csv(HERE/"cluster_capital.csv",index=False,encoding="utf-8-sig")


def main():
    if "--prepare" in sys.argv:prepare();return
    if "--tests" in sys.argv:tests();return
    if "--year" in sys.argv:
        with ThreadPoolExecutor(max_workers=2) as pool:rows=[r for groups in pool.map(year,range(1997,2027)) for r in groups]
        pd.DataFrame(rows).to_csv(HERE/"cluster_years.csv",index=False,encoding="utf-8-sig");return
    perm="--placebo" in sys.argv
    with ThreadPoolExecutor(max_workers=2) as pool:groups=list(pool.map(lambda k:run(k,perm),["main","early","old","reserved","extension","lifetime"]))
    pd.DataFrame([r for rows,_,_ in groups for r in rows]).to_csv(HERE/("permutation_results.csv" if perm else "cluster_results.csv"),index=False,encoding="utf-8-sig")
    if not perm:
        pd.DataFrame([r for _,v,_ in groups for r in v]).to_csv(HERE/"drawdown_sources.csv",index=False,encoding="utf-8-sig")
        pd.DataFrame([r for _,_,v in groups for r in v]).to_csv(HERE/"trough_years.csv",index=False,encoding="utf-8-sig")


if __name__=="__main__":main()
