"""Daily counts, event calendars and archival inputs. Local pre-adjusted OHLC only."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"ordinary_pullbacks"))
from research import R,J,BASE,PREVIOUS,PERIODS,sources,dump,sha
from old_data import load
from study import lifetime_cagr

OUT=BASE/"market_reclaims"
OUT.mkdir(exist_ok=True)
KEYS=("reclaim","damage","flush","confirm","intraday","deep","divergence")
PRIMARY=("reclaim","confirm","damage","divergence")


def calendar_mask(dates):
    days=dates.strftime("%m-%d")
    return ~(((days>="01-15")&(days<="03-15"))|((days>="09-20")&(days<="10-20")))


def daily_counts(dates,pan):
    fields="eligible new_low recovered upper adv deep_low half_recovered".split()
    counts={f:np.zeros(len(dates),int) for f in fields}
    returns=np.zeros(len(dates))
    for j in range(len(pan["close"])):
        c=pan["close"][j];h=pan["high"][j];l=pan["low"][j];v=pan["volume"][j]>0
        history=np.cumsum(v)
        continuous=history[20:]-np.r_[0,history[:-21]]==21
        ix=20+np.flatnonzero(continuous&(history[20:]>=101))
        if not len(ix):continue
        floor=pd.Series(l).rolling(20).min().shift().to_numpy()[ix]
        valid_low=l[ix]<floor*(1.-1e-10)
        previous=c[ix-1]
        deep=l[ix]<=previous*.97
        terms=(1,valid_low,valid_low&(c[ix]>=floor),c[ix]>(h[ix]+l[ix])*.5,c[ix]>previous,
               deep,deep&(c[ix]>=.5*(previous+l[ix])))
        for field,term in zip(fields,terms):counts[field][ix]+=term
        returns[ix]+=c[ix]/previous-1
    g=pd.DataFrame(counts,index=dates);den=g.eligible.where(g.eligible>=100)
    for field in ("new_low","upper","adv","deep_low"):
        g[field+"_rate"]=g[field]/den
    g["recovery_rate"]=g.recovered/g.new_low.where(g.new_low>0)
    g["deep_recovery_rate"]=g.half_recovered/g.deep_low.where(g.deep_low>0)
    g["ew_return"]=returns/den
    g["ew_index"]=(1+g.ew_return.fillna(0)).cumprod()
    return g


def signals(g,ordinary=True):
    dates=g.index;allow=calendar_mask(dates) if ordinary else np.ones(len(g),bool)
    low=g.new_low_rate.to_numpy();recover=g.recovery_rate.to_numpy();upper=g.upper_rate.to_numpy()
    adv=g.adv_rate.to_numpy();eq=g.ew_index.to_numpy()
    raw=np.zeros((len(g),len(KEYS)),bool)
    flush=low>=.35;raw[:,0]=flush&(recover>=.6)&(upper>=.6)
    raw[:,1]=flush&(recover<=.35)&(upper<=.4);raw[:,2]=flush
    raw[:,4]=(g.deep_low_rate>=.6)&(g.deep_recovery_rate>=.6);raw[:,5]=raw[:,0]&(low>=.5)
    immediate=divergent=-1000
    for t in range(len(g)):
        if not allow[t]:
            immediate=divergent=-1000;continue
        if 1<=t-immediate<=5 and adv[t]>=.6 and low[t]<=.15:raw[t,3]=True;immediate=-1000
        if 3<=t-divergent<=20 and eq[t]<=eq[divergent]*1.02 and low[t]<=low[divergent]*.5 and adv[t]>.5:
            raw[t,6]=True;divergent=-1000
        if flush[t]:immediate=divergent=t
    final=np.zeros_like(raw);last=np.full(len(KEYS),-1000)
    for t in range(len(g)-1):
        if not allow[t] or not allow[t+1]:continue
        hit=raw[t]&(t-last>10)
        final[t,hit]=True;last[hit]=t
    result=pd.DataFrame(final,index=dates,columns=KEYS)
    return result


def tape(clock,cal,filename):
    days=pd.read_csv(PREVIOUS/f"before_{clock}.txt",sep=" ",usecols=["date","nat_pre_both"])
    ds=pd.DatetimeIndex(pd.to_datetime(days.date))
    x=cal.reindex(ds,fill_value=False).to_numpy(dtype=np.uint64)
    bits=(x*(np.uint64(1)<<np.arange(x.shape[1],dtype=np.uint64))).sum(axis=1)
    days["signals"]=bits
    days.to_csv(OUT/f"{filename}_{clock}.txt",sep=" ",index=False)


def prepare():
    _,dates,p=load(BASE/"lifetime");g=daily_counts(dates,p)
    g.to_parquet(OUT/"daily.parquet")
    normal=signals(g);whole=signals(g,False)
    cal=pd.concat([normal,whole[["reclaim","confirm"]].add_suffix("_all")],axis=1)
    rows=[]
    for key in cal:
        for t in np.flatnonzero(cal[key].to_numpy()):
            rows.append(dict(rule=key,signal=str(dates[t].date()),scheduled_open=str(dates[t+1].date()),
                             n=int(g.eligible.iloc[t]),new_low=g.new_low_rate.iloc[t],recovered=g.recovery_rate.iloc[t],
                             upper=g.upper_rate.iloc[t],advance=g.adv_rate.iloc[t],day_return=g.ew_return.iloc[t]))
    pd.DataFrame(rows).to_csv(HERE/"event_dates.csv",index=False,encoding="utf-8-sig")
    for clock in ("present","old","reserved","lifetime"):tape(clock,cal,"days")
    checks=0
    for cutoff in ("2003-12-31","2008-09-18","2015-06-18","2020-03-16","2024-09-27","2026-08-10"):
        t=dates.searchsorted(cutoff)
        x=signals(g.iloc[:t+1])
        pd.testing.assert_frame_equal(x.iloc[:-1],normal.iloc[:t]);checks+=1
    dump(HERE/"prefixes.json",dict(trailing_clocks_checked=checks))
    print(cal[cal.index>="1997"].sum().to_dict(),flush=True)


if __name__=="__main__":prepare()
