"""Policy-confirmed exits, fair-date controls, and funding checks across prior cycles."""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from study_policy import HERE,OUT,PERIODS,REPS,inputs,schedule,replay,summarize,event_list
from reaction import condition


def signals(ds,m,core,starts,announcements):
    _,records=condition(ds,starts,m)
    flags=np.zeros(len(ds),np.uint64);idx=core["index"];draw=idx/idx.rolling(60).max()-1
    rows=[]
    for k,r in enumerate(records):
        if r["persistent"] is None:continue
        t=ds.get_loc(r["persistent"]);a=announcements[k]
        prev=ds.searchsorted(a)-1
        # The pre-sample time since the last cut is unknown for the first event.
        fresh=None if k==0 else (a-announcements[k-1]).days>=180
        mask=1|(1<<(1 if draw[prev]<=-.10 else 2))
        if fresh is not None:mask|=1<<(3 if fresh else 4)
        if a!=pd.Timestamp("2024-09-24"):mask|=1<<5
        if a.year!=2024:mask|=1<<6
        flags[t]|=np.uint64(mask)
        rows.append(dict(announcement=str(a.date()),confirmation_buy=r["persistent"],previous_market_close=str(ds[prev].date()),
                    drawdown60=draw[prev],first_after_six_months=fresh,market_floor_reference=str(ds[t-5].date())))
    return flags,rows


def prepare():
    dates,m,core=inputs();e=event_list();ann=list(e.announcement);starts=dates.searchsorted(e.announcement,side="right")
    tape,rows=signals(dates,m,core,starts,ann);schedule(core,tape,"extended")
    pd.DataFrame(rows).to_csv(HERE/"confirmed_dates.csv",index=False,encoding="utf-8-sig")
    pseudo=pd.read_csv(OUT/"matched_dates.csv")
    controls={bit:np.zeros(len(dates),np.uint64) for bit in (0,1,2,3,4)}
    for seed,g in pseudo.groupby("seed"):
        ii=sorted(dates.get_indexer(pd.to_datetime(g.control)))
        shadow,_=signals(dates,m,core,ii,[dates[i-1] for i in ii])
        for b,out in controls.items():out|=((shadow>>np.uint64(b))&np.uint64(1))<<np.uint64(seed)
    for b,out in controls.items():schedule(core,out,"ex_null"+str(b))


def main():
    import sys
    if "--null" in sys.argv:
        def test(job):
            tag,key,rule=job;a,b=PERIODS[tag];cal="ex_null"+str(key)
            op="batch_extended" if rule=="renew40" else "batch"
            d=replay(a,b,"matched_"+rule+"_"+tag,cal,REPS,option=op)
            return [dict(matched_for=rule,**r) for r in summarize(d,tag,a,b) if r["sample"]=="inception" and r["account"]!="base"]
        jobs=[(tag,bit,r) for tag in PERIODS for bit,r in [(0,"renew40"),(1,"drawdown10"),(2,"normal10"),(3,"fresh10"),(4,"repeat10")]]
        with ThreadPoolExecutor(max_workers=2) as ex:rows=[r for g in ex.map(test,jobs) for r in g]
        pd.DataFrame(rows).to_csv(HERE/"extension_placebo.csv",index=False,encoding="utf-8-sig")
    elif "--rolling" in sys.argv:
        def four(y):
            a=f"{y}-01-01";b=f"{y+3}-12-31";d=replay(a,b,"ex_four_"+str(y),"extended",option="ex_quick")
            return [r for r in summarize(d,f"{y}–{y+3}",a,b) if r["sample"]=="inception"]
        with ThreadPoolExecutor(max_workers=2) as ex:rows=[r for g in ex.map(four,range(2009,2023)) for r in g]
        pd.DataFrame(rows).to_csv(HERE/"extension_four_years.csv",index=False,encoding="utf-8-sig")
    else:
        prepare()
        def test(tag):
            a,b=PERIODS[tag];d=replay(a,b,"extended_"+tag,"extended",option="extended")
            ref=pd.read_parquet(OUT/f"reaction_{tag}.parquet",filters=[("rule","==","persist10")]).set_index(["symbol","account","mode"]).sort_index()
            z=d[d.rule=="persist10"].set_index(ref.index.names).sort_index()
            for col in ("nav","mdd","sells","buys"):np.testing.assert_allclose(ref[col],z[col],atol=1e-10,rtol=1e-10)
            return summarize(d,tag,a,b)
        with ThreadPoolExecutor(max_workers=2) as ex:rows=[r for g in ex.map(test,PERIODS) for r in g]
        pd.DataFrame(rows).to_csv(HERE/"extension_results.csv",index=False,encoding="utf-8-sig")


if __name__=="__main__":main()
