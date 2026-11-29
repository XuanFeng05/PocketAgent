from concurrent.futures import ThreadPoolExecutor
import sys
import numpy as np
import pandas as pd
from market_recovery import HERE,OUT,BASE,PREVIOUS,PERIODS,calendar_mask,load,tape
from research_run import replay,summary

NAMES=("intraday","atr","large_atr","strong_close","weak_close","union","both","union_deep","no_recovery")


def generate():
    _,dates,p=load(BASE/"lifetime");g=pd.read_parquet(OUT/"daily.parquet")
    count=np.zeros((5,len(dates)),int)
    for j in range(len(p["close"])):
        valid=p["volume"][j]>0;cl=p["close"][j];lo=p["low"][j];hi=p["high"][j]
        history=np.cumsum(valid);continuous=history[21:]-np.r_[0,history[:-22]]==22
        ix=21+np.flatnonzero(continuous&(history[21:]>=101))
        if not len(ix):continue
        prev=np.r_[np.nan,cl[:-1]]
        tr=np.maximum(hi-lo,np.maximum(abs(hi-prev),abs(lo-prev)))
        atr=pd.Series(tr).rolling(20).mean().shift().to_numpy()[ix]
        prev=prev[ix];gap=prev-lo[ix];reg=gap>=atr;large=gap>=1.5*atr
        rebound=cl[ix]>=.5*(prev+lo[ix])
        count[:,ix]+=np.stack([np.ones(len(ix),int),reg,reg&rebound,large,large&rebound])
    n,a,b,c,d=count;den=np.where(n>=100,n,np.nan)
    g["atr_n"]=n;g["atr_deep"]=a/den;g["atr_repair"]=b/np.where(a,a,np.nan)
    g["big_deep"]=c/den;g["big_repair"]=d/np.where(c,c,np.nan)
    orig=(g.deep_low_rate>=.6)&(g.deep_recovery_rate>=.6)
    atr=(g.atr_deep>=.5)&(g.atr_repair>=2/3)
    deep=(g.new_low_rate>=.5)&(g.recovery_rate>=.6)&(g.upper_rate>=.6)
    raw=pd.DataFrame(dict(intraday=orig,atr=atr,large_atr=(g.big_deep>=.3)&(g.big_repair>=2/3),
                strong_close=orig&(g.adv_rate>=2/3),weak_close=orig&(g.adv_rate<2/3),union=orig|atr,both=orig&atr,
                union_deep=orig|deep,no_recovery=g.atr_deep>=.5),index=dates)
    cal=raw.copy();allow=calendar_mask(dates)
    for field in raw:
        next_allowed=-100;on=np.zeros(len(g),bool)
        for t in np.flatnonzero(raw[field].to_numpy()&allow&np.r_[allow[1:],False]):
            if t>=next_allowed:on[t]=True;next_allowed=t+11
        cal[field]=on
    g.to_parquet(OUT/"range_metrics.parquet");cal.to_parquet(OUT/"range_events.parquet")
    records=[]
    for k in cal:
        for i in np.flatnonzero(cal[k]):
            records.append(dict(rule=k,signal=str(dates[i].date()),entry=str(dates[i+1].date()),
                n=int(n[i]),atr_low=g.atr_deep.iloc[i],atr_recovered=g.atr_repair.iloc[i],pct_low=g.deep_low_rate.iloc[i],
                pct_recovered=g.deep_recovery_rate.iloc[i],adv=g.adv_rate.iloc[i]))
    pd.DataFrame(records).to_csv(HERE/"range_dates.csv",index=False,encoding="utf-8-sig")
    for clock in ("present","old","reserved","lifetime"):
        tape(clock,cal,"range")
        f=OUT/f"range_{clock}.txt";s=pd.read_csv(f,sep=" ")
        scheduled=s.nat_pre_both.shift(-1,fill_value=0).gt(0).to_numpy(dtype=np.uint64)
        s["signals"]=s.signals.to_numpy(dtype=np.uint64)|(scheduled<<np.uint64(63))
        s.to_csv(f,index=False,sep=" ")


def regular(tag):
    a,b,y=PERIODS[tag];d=replay(tag,a,b,"range_"+tag,"range",schedule="range")
    incumbent=pd.read_parquet(OUT/f"{tag}.parquet",filters=[("rule","in",["base","intraday"])]).set_index(["symbol","rule","account","mode"]).sort_index()
    z=d[d.rule.isin(["base","intraday"])&~d.account.isin(["plus25","plus75","plus100"])].set_index(incumbent.index.names).sort_index()
    assert z.index.equals(incumbent.index)
    for col in ("nav","mdd","buys","sells","new_buys"):np.testing.assert_allclose(z[col],incumbent[col],atol=1e-10,rtol=1e-10)
    rows=summary(d,tag,y,b,"observed")
    if tag!="lifetime":rows+=summary(d,tag,y,b,"inception")
    print(tag,flush=True);return rows


def year(yr):
    stage=next(k for k,(a,b,_) in PERIODS.items() if k!="lifetime" and int(a)<=yr<=int(b[:4]))
    b=min(f"{yr}-12-31",PERIODS[stage][1])
    d=replay(stage,str(yr),b,"range_"+str(yr),"range_quick",schedule="range")
    return summary(d,str(yr),1 if yr<2026 else None,b,"inception")


def omissions():
    cal=pd.read_parquet(OUT/"range_events.parquet");rows=[]
    for stage in ("main","extension"):
        a,b,y=PERIODS[stage];dates=cal.index
        for k in ("intraday","atr","union","union_deep"):
            hit=cal[k];included=np.flatnonzero(hit.to_numpy()&(dates>=pd.Timestamp(a))&(dates<=pd.Timestamp(b)))
            all_cases={"full":hit.copy()}
            for t in included:
                v=hit.copy();v.iloc[t]=False;all_cases[str(dates[t].date())]=v
            v=hit.copy();v.loc[v.index.year==2024]=False;all_cases["no_new_2024"]=v
            assert len(all_cases)<=63
            ext=f"drop_{stage}_{k}";tape("present",pd.DataFrame(all_cases),ext)
            for flag in (["none","holidays","whole_year"] if stage=="main" else ["none"]):
                d=replay(stage,a,b,ext+"_"+flag,"batch"+str(len(all_cases)),flag,ext)
                stats=summary(d,stage,y,b,"inception")
                for r in stats:
                    r["signal"]=k;r["omit_base"]=flag
                    r["omit_new"]=list(all_cases)[int(r["rule"][7:])] if r["rule"]!="base" else "no_additions"
                    rows.append(r)
    pd.DataFrame(rows).to_csv(HERE/"range_omissions.csv",index=False,encoding="utf-8-sig")


def main():
    if "--annual" in sys.argv:
        with ThreadPoolExecutor(max_workers=2) as pool:rows=[x for g in pool.map(year,range(1997,2027)) for x in g]
        pd.DataFrame(rows).to_csv(HERE/"range_years.csv",index=False,encoding="utf-8-sig");return
    if "--omissions" in sys.argv:omissions();return
    generate()
    with ThreadPoolExecutor(max_workers=2) as pool:rows=[x for g in pool.map(regular,["main","early","extension","old","reserved","lifetime"]) for x in g]
    pd.DataFrame(rows).to_csv(HERE/"range_results.csv",index=False,encoding="utf-8-sig")


if __name__=="__main__":main()
