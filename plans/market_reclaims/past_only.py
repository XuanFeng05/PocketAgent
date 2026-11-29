"""Causal gates and date-matched funded counterfactuals; the latter are retrospective controls."""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from market_recovery import HERE,OUT,BASE,PERIODS,calendar_mask,dump
from failure import schedule
from research_run import replay,summary


def gates(cal,forward):
    ds=cal.index;events=np.flatnonzero(cal.to_numpy())
    four=np.zeros(len(ds),bool);eight=four.copy();rows=[]
    for t in events:
        complete=[i for i in events if i+21<=t and np.isfinite(forward[i])]
        last4=np.array([forward[i] for i in complete[-4:]]);last8=np.array([forward[i] for i in complete[-8:]])
        four[t]=len(last4)==4 and (last4>0).sum()>=3
        eight[t]=len(last8)==8 and (last8>0).sum()>=5 and last8.mean()>0
        rows.append(dict(signal=str(ds[t].date()),settled=len(complete),prior4_winners=int((last4>0).sum()),
                         last_matured=str(ds[complete[-1]+21].date()) if complete else None,allow4=four[t],allow8=eight[t]))
    s=pd.DataFrame(dict(always=cal,four=four,eight=eight),index=ds)
    for k in range(3,11):s[str(k)]=False
    s["size_signal"]=four
    return s,rows


def capacity(indices):
    last=-1000;n=0
    for i in indices:
        if i>last+10:last=i;n+=1
    return n


def calendars():
    m=pd.read_parquet(OUT/"daily.parquet");ds=m.index;normal=calendar_mask(ds)
    actual=pd.read_parquet(OUT/"range_events.parquet").intraday
    f=pd.read_parquet(OUT/"date_returns.parquet").f20.to_numpy()
    gate,rows=gates(actual,f);pd.DataFrame(rows).to_csv(HERE/"gate_dates.csv",index=False,encoding="utf-8-sig")
    for stop in ("2003-12-31","2014-01-02","2022-04-27","2025-04-09","2026-11-20"):
        t=ds.searchsorted(stop);limited=f[:t+1].copy();limited[max(0,t-20):]=np.nan
        short,_=gates(actual.iloc[:t+1],limited);pd.testing.assert_frame_equal(short,gate.iloc[:t+1])
    schedule(gate,"gate",("present","old","reserved","lifetime"))
    broad=pd.read_csv(BASE/"lifetime/market.txt",sep=" ").breadth.shift().to_numpy()
    momentum=m.ew_index.pct_change(5).shift().to_numpy()
    valid=normal&np.r_[normal[1:],False]&m.eligible.ge(100).to_numpy()&np.isfinite(momentum)
    all_events=np.flatnonzero(actual);draws=np.zeros((len(ds),48),bool);audit=[]
    for seed in range(48):
        rng=np.random.default_rng([620913,seed]);last_year=-1000
        for y in sorted(set(ds.year[all_events])):
            eve=all_events[ds.year[all_events]==y]
            initial=np.flatnonzero(valid&(ds.year==y)&(np.arange(len(ds))>last_year+10))
            for buffer in (10,7,5,2,0):
                pool=initial[np.abs(initial[:,None]-all_events[None,:]).min(axis=1)>buffer]
                if capacity(pool)>=len(eve):break
            if capacity(pool)<len(eve):raise RuntimeError(("not enough matched dates",y,len(eve)))
            chosen=[]
            for k,i in enumerate(eve):
                distance=abs(broad[pool]-broad[i])/.1+abs(momentum[pool]-momentum[i])/.025+.3*(ds.dayofweek[pool]!=ds.dayofweek[i])
                nearest=np.argsort(distance,kind="stable")
                # Sampling from the near matches cannot consume the slots needed for the year's other events.
                okay=[]
                for n in nearest:
                    if capacity(pool[abs(pool-pool[n])>10])>=len(eve)-k-1:
                        okay.append(n)
                        if len(okay)==16:break
                n=rng.choice(okay);a=pool[n];chosen.append(a)
                audit.append(dict(seed=seed,year=y,signal=str(ds[i].date()),control=str(ds[a].date()),buffer=buffer,distance=distance[n]))
                pool=pool[abs(pool-a)>10]
            draws[chosen,seed]=True;last_year=max(chosen)
        assert np.min(np.diff(np.flatnonzero(draws[:,seed])))>10
        for y in np.unique(ds.year):assert draws[ds.year==y,seed].sum()==actual[ds.year==y].sum()
    for chunk in range(2):
        frame=pd.DataFrame(draws[:,24*chunk:24*(chunk+1)],index=ds)
        schedule(frame,f"lotmatch{chunk}",("present","old","reserved","lifetime"))
    pd.DataFrame(audit).to_csv(OUT/"placebo_dates.csv",index=False)
    dump(HERE/"matched_dates_check.json",dict(seeds=48,events_per_seed=int(actual.sum()),prefixes=5,
             min_buffer=min(row["buffer"] for row in audit),max_buffer=max(row["buffer"] for row in audit)))


def run(tag,placebo):
    a,b,y=PERIODS[tag]
    if not placebo:
        d=replay(tag,a,b,"gate_"+tag,"gate",schedule="gate")
        new=d[d.rule=="always"].set_index(["symbol","mode"]).sort_index()
        prior=pd.read_parquet(OUT/f"final_{tag}.parquet",filters=[("rule","==","confirm_filtered"),("account","==","plus100")]).set_index(new.index.names).sort_index()
        for field in ("nav","mdd","sells","buys"):np.testing.assert_allclose(new[field],prior[field],atol=1e-10,rtol=1e-10)
        return summary(d,tag,y,b,"observed" if tag=="lifetime" else "inception")
    rows=[]
    for k in range(2):
        d=replay(tag,a,b,f"matched{k}_{tag}","lotmatch24",schedule=f"lotmatch{k}")
        for row in summary(d,tag,y,b,"observed" if tag=="lifetime" else "inception"):
            if row["rule"]!="base":
                row["seed"]=k*24+int(row["rule"][7:]);assert row["mode"]==3;rows.append(row)
    return rows


def main():
    import sys
    placebo="--matched" in sys.argv
    if not placebo:calendars()
    with ThreadPoolExecutor(max_workers=2) as pool:rows=[r for g in pool.map(lambda tag:run(tag,placebo),["main","extension","early","old","reserved","lifetime"]) for r in g]
    pd.DataFrame(rows).to_csv(HERE/("account_placebo.csv" if placebo else "gate_results.csv"),index=False,encoding="utf-8-sig")


if __name__=="__main__":main()
