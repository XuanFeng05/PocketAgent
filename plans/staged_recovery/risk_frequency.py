"""Past market event frequency, date-matched size controls, and bounded rolling risk usage."""
from bisect import bisect_left
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import subprocess
import sys
import numpy as np
import pandas as pd

from study_stage import HERE,OUT,PRIOR,PREVIOUS,BASE,J,PERIODS,sources,EXE,summarize,dump
from past_event import dates_for,antecedents,load,KINDS,proposals

NAMES=("full","new_risk","risk5_vol","all65","all75","all85","risk_random","event_average",
       "first63","cluster63","reverse63","first126","cluster126","reverse126","sqrt126","linear126","sqrt252","linear252",
       "combined126","bothrisk126","quota6","quota10","quota15","annual10","allquota10","allquota15","estimate")


def prepare():
    names,dates,p=load(BASE/"lifetime");parts={};needed=set()
    for stage in ("main","reserved","old","lifetime"):
        ds,flags=dates_for(stage);f,_,clock=sources(stage);js=pd.Index(names).get_indexer((f/"names.txt").read_text().split())
        parts[clock]=(ds,flags,js)
        for i,k in zip(*np.where(flags)):
            t=dates.get_loc(ds[i])
            if t>=2:needed.add((t,k))
    idx=np.array(sorted({t for t,_ in needed}));pos=dict(zip(idx,range(len(idx))))
    raw=np.memmap(PREVIOUS/"raw_lifetime.bin",dtype="<f8",mode="r",shape=(len(dates),len(names)))
    _,_,groups,random=antecedents(names,dates,p,idx,raw)
    ds,flags,_=parts["lifetime"]
    rec=np.flatnonzero(flags[:,4]);any_shock=np.flatnonzero(flags[:,3]|flags[:,4])
    past=pd.read_csv(HERE/"event_history.csv",parse_dates=["entry","mature"])
    histories=dict(tuple(past.groupby(["kind","group"])))
    def history(t,k,g):
        frame=histories.get((KINDS[k],g))
        if frame is None:return np.empty((0,5))
        return frame[frame.mature<dates[t]].tail(8)[["median","win","mean","mean_square","q80_dd"]].to_numpy()
    handles={clock:(OUT/f"freq_{clock}.bin").open("wb") for clock in parts};records=[]
    try:
        for t,k in sorted(needed):
            base=.5 if k==3 else 1.;r=groups[pos[t]];placebo=random[pos[t]]
            vol_rules=[];q=[];vol_random=[]
            for g in (1,2,3,0):
                h=history(t,k,g)
                vol_rules.append(proposals(h,base)[2]);q.append(np.median(h[:,4]) if len(h)>=4 else .10)
            for g in (4,5,6,0):vol_random.append(proposals(history(t,k,g),base)[2])
            risk=np.array(vol_rules)[r];rnd=np.array(vol_random)[placebo];estimate=np.array(q)[r]
            ok=r>=0;total=risk[ok].sum();num=ok.sum();den=num-ok.astype(int)
            avg=(total-np.where(ok,risk,0))/np.maximum(den,1);avg=np.where(den>0,avg,base*.5)
            prior=lambda arr,h:bisect_left(arr,t)-bisect_left(arr,t-h)
            c63=prior(rec,63);c126=prior(rec,126);a126=prior(any_shock,126);a252=prior(any_shock,252)
            F=lambda w:np.full(len(r),w)
            cols=[F(base),risk if k==4 else F(base),risk,F(.65*base),F(.75*base),F(.85*base),rnd,avg]
            for n in (c63,c126):
                c=(1,.5,.25)[min(n,2)]
                cols.extend([F(base*(n==0 if k==4 else 1)),F(base*(c if k==4 else 1)),
                             F(base*((.25,.5,1)[min(n,2)] if k==4 else 1))])
            for n in (a126,a252):
                cols.extend([F(base/(np.sqrt(n+1) if k>=3 else 1)),F(base/(n+1 if k>=3 else 1))])
            cols.extend([np.minimum(risk,base/np.sqrt(a126+1)) if k>=3 else F(base),
                         np.minimum(risk,base/np.sqrt(a126+1)) if k>=3 else risk])
            cols.extend([F(base) for _ in range(6)])
            cols.append(estimate)
            assert len(cols)==len(NAMES)
            value=np.rint(np.clip(np.stack(cols,axis=1),0,1)*1e4).astype("<u2")
            for clock,(ds,fl,js) in parts.items():
                i=ds.get_indexer([dates[t]])[0]
                if i>=0 and fl[i,k]:value[js].tofile(handles[clock])
            records.append(dict(entry=str(dates[t].date()),kind=KINDS[k],rec63=c63,rec126=c126,shock126=a126,shock252=a252,
                                mean_risk_weight=risk[ok].mean() if ok.any() else np.nan))
    finally:
        for f in handles.values():f.close()
    (OUT/"freq_names.txt").write_text("\n".join(NAMES),encoding="ascii")
    pd.DataFrame(records).to_csv(HERE/"frequency_dates.csv",index=False,encoding="utf-8-sig")


def execute(stage,a,b,label,quick=False,omit="none",capital=100000):
    f,m,clock=sources(stage);raw=J/"indicator_selection/raw_open.bin" if clock=="present" else PREVIOUS/f"raw_{clock}.bin"
    path=OUT/f"freq_{label}.csv"
    subprocess.run([str(EXE),str(f),str(m/"market.txt"),str(PRIOR/f"failure_{clock}.txt"),str(raw),a,b,
          str(path),str(OUT/f"freq_log_{label}.csv"),"quick" if quick else str(capital),omit,
          str(OUT/f"history_{clock}.txt"),str(OUT/f"freq_{clock}.bin"),str(OUT/"freq_names.txt"),"freq"],check=True)
    d=pd.read_csv(path,low_memory=False);d.to_parquet(OUT/f"freq_{label}.parquet",index=False)
    return d


def regular(stage):
    a,b,y=PERIODS[stage];d=execute(stage,a,b,stage)
    v=d[d.rule.isin(["full","new_risk","risk5_vol"])].set_index(["symbol","rule","mode"]).sort_index()
    old=pd.read_parquet(OUT/f"weighted_{stage}.parquet",filters=[("rule","in",["full","new_risk","risk5_vol"])]).set_index(v.index.names).sort_index()
    assert old.index.equals(v.index)
    for field in ("nav","mdd","buys","sells","weight"):np.testing.assert_allclose(old[field],v[field],atol=1e-10,rtol=1e-10)
    rows=summarize(d,stage,y,b,"observed")
    if stage!="lifetime":rows+=summarize(d,stage,y,b,"inception")
    print(stage,"three incumbent controls match",flush=True);return rows


def annual(y):
    tag=next(k for k,(a,b,_) in PERIODS.items() if k!="lifetime" and int(a)<=y<=int(b[:4]))
    end=min(f"{y}-12-31",PERIODS[tag][1]);d=execute(tag,str(y),end,str(y),quick=True)
    return summarize(d,str(y),1 if y<2026 else None,end,"inception")


def tests():
    jobs=[]
    for tag in ("main","extension"):
        a,b,y=PERIODS[tag];cal=pd.read_csv(HERE.parent/"market_reclaims/range_dates.csv")
        for exc in [*cal[cal.rule.eq("intraday")&cal.entry.between(a,b)].entry,*(["holidays"] if tag=="main" else [])]:
            jobs.append((tag,a,b,y,exc))
    def one(task):
        tag,a,b,y,exc=task;d=execute(tag,a,b,tag+"_"+exc,quick=True,omit=exc)
        return [dict(omitted=exc,**r) for r in summarize(d,tag,y,b,"inception")]
    with ThreadPoolExecutor(max_workers=2) as pool:rows=[r for block in pool.map(one,jobs) for r in block]
    pd.DataFrame(rows).to_csv(HERE/"frequency_omissions.csv",index=False,encoding="utf-8-sig")
    rows=[]
    for c in (10000,30000,100000,500000):
        d=pd.read_parquet(OUT/"freq_main.parquet") if c==100000 else execute("main","2022","2025-12-31",f"capital_{c}",capital=c)
        rows.extend([dict(capital=c,**r) for r in summarize(d[d["mode"]==3],"main",4,"2025-12-31","inception")])
    pd.DataFrame(rows).to_csv(HERE/"frequency_capital.csv",index=False,encoding="utf-8-sig")


def main():
    if "--prepare" in sys.argv:prepare();return
    if "--year" in sys.argv:
        with ThreadPoolExecutor(max_workers=2) as pool:rows=[r for g in pool.map(annual,range(1997,2027)) for r in g]
        pd.DataFrame(rows).to_csv(HERE/"frequency_years.csv",index=False,encoding="utf-8-sig")
    elif "--tests" in sys.argv:tests()
    else:
        with ThreadPoolExecutor(max_workers=2) as pool:rows=[r for g in pool.map(regular,["main","early","extension","old","reserved","lifetime"]) for r in g]
        pd.DataFrame(rows).to_csv(HERE/"frequency_results.csv",index=False,encoding="utf-8-sig")


if __name__=="__main__":main()
