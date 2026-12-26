"""Point-in-time reserve-ratio calendars and independent per-symbol cash accounts."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from datetime import timedelta
import subprocess
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"staged_recovery"))
from study_stage import R,J,BASE,PRIOR,PREVIOUS,OUT as STAGED,sha,dump,lifetime_cagr
from old_data import load

OUT=BASE/"reserve_policy";OUT.mkdir(exist_ok=True)
PANEL=BASE/"lifetime"
PERIODS={"early":("2008-03-01","2013-12-31"),"middle":("2014-01-01","2021-12-31"),
         "main":("2022-01-01","2025-12-31"),"all":("2008-03-01","2025-12-31")}
REPS=32


def annual_span(a,b):
    start=pd.Timestamp(a);end=pd.Timestamp(b)+timedelta(days=1)
    return (end.year-start.year) if (end.month,end.day)==(start.month,start.day) else (end-start).days/365.2425


def inputs():
    market=pd.read_csv(PANEL/"market.txt",sep=" ")
    core=pd.read_csv(BASE/"price_shocks/sellcal_lifetime.txt",sep=" ",usecols=["date","nat_pre_both","signals","index","allocation"])
    assert core.date.equals(market.date)
    dates=pd.DatetimeIndex(pd.to_datetime(core.date))
    return dates,market,core


def event_list():
    e=pd.read_csv(HERE/"events.csv",parse_dates=["announcement","effective","effective_known"])
    links=set(pd.read_csv(HERE/"sources.csv").key)
    assert e.announcement.is_monotonic_increasing and e.announcement.is_unique
    assert ((e.announcement<=e.effective_known)&(e.effective_known<=e.effective)).all()
    assert all(set(s.split())<=links for s in e.sources)
    return e


def schedule(core,flags,label):
    x=core.copy();x["entry_flags"]=flags
    x.to_csv(OUT/f"{label}.txt",sep=" ",index=False)


def prepare():
    dates,market,core=inputs();e=event_list()
    flags=np.zeros(len(dates),np.uint64);rows=[]
    for r in e.itertuples():
        t=dates.searchsorted(r.announcement,side="right")
        eff=max(dates.searchsorted(r.effective),dates.searchsorted(r.effective_known,side="right"))
        okay=market.rising[t]>.5 and market.ew_return[t]>0
        orders=[(0,t),(1,eff),(2,t+5),(3 if okay else 4,t+1)]
        if not r.special_scope:orders.append((5,t))
        if r.announcement!=pd.Timestamp("2024-09-24"):orders.append((6,t))
        if r.announcement.year!=2024:orders.append((7,t))
        for bit,when in orders:flags[when]|=np.uint64(1<<bit)
        rows.append(dict(announcement=str(r.announcement.date()),effective=str(r.effective.date()),entry=core.date[t],
                    effective_entry=core.date[eff],confirm_entry=core.date[t+1],delay_entry=core.date[t+5],positive=int(okay)))
    orders=pd.DataFrame(rows);orders.to_csv(HERE/"trade_dates.csv",index=False,encoding="utf-8-sig")
    schedule(core,flags,"actual");return orders


def summarize(d,tag,start,end):
    ref=d[d.account=="base"].set_index(["symbol","mode"])
    rows=[];y=annual_span(start,end)
    for (key,account,mode),g in d.groupby(["rule","account","mode"]):
        for label,keep in [("inception",g.ready.eq(1)),("observed",g.quoted.gt(0))]:
            z=g[keep].set_index("symbol");old=ref.xs(mode,level=1).loc[z.index]
            ann=z.nav**(1/y)-1
            higher=z.nav.gt(old.nav+1e-10);lower=z.mdd.lt(old.mdd-1e-10)
            rows.append(dict(period=tag,rule=key,account=account,mode=mode,sample=label,n=len(z),positive=int((z.nav>1+1e-10).sum()),
                       median=z.nav.median()-1,cagr=ann.median(),mdd=z.mdd.median(),joint=int((ann.gt(.20)&z.mdd.le(.15)).sum()),
                       both=int((higher&lower).sum()),higher=int(higher.sum()),lower_dd=int(lower.sum()),never=z.buys.eq(0).sum(),
                       policy_buys=z.new_buys.median(),mean_weight=z.mean_weight.mean(),buys=z.buys.median(),worst=z.nav.min()-1))
    return rows


def replay(start,end,label,calendar="actual",batch=0,capital=100000,option=None):
    with TemporaryDirectory(dir=OUT) as tmp:
        out=Path(tmp)/"account.csv"
        subprocess.run([str(R/"runtime_layer/tmp/reserve_policy.exe"),str(PANEL),str(OUT/f"{calendar}.txt"),str(PREVIOUS/"raw_lifetime.bin"),
                        start,end,str(out),option or ("batch" if batch else "all"),str(capital),str(batch)],check=True)
        d=pd.read_csv(out,low_memory=False);d.to_parquet(OUT/f"{label}.parquet",index=False)
    return d


def run(tag,calendar="actual",batch=0):
    a,b=PERIODS[tag];d=replay(a,b,f"{calendar}_{tag}",calendar,batch)
    print(calendar,tag,flush=True);return summarize(d,tag,a,b)


def event_returns():
    """Hold one market window at a time, with separate cash for each eligible stock."""
    sy,ds,p=load(PANEL);_,_,core=inputs();rows=[];details=[]
    raw=np.memmap(PREVIOUS/"raw_lifetime.bin",mode="r",dtype="<f8",shape=(len(ds),len(sy)))
    orders=pd.read_csv(HERE/"trade_dates.csv");ev=event_list()
    calculated=set()
    if (OUT/"matched_dates.csv").exists():
        candidates=pd.read_csv(OUT/"matched_dates.csv").control.unique()
    else:candidates=[]
    pairs=[(r.entry,r.announcement,"actual") for r in orders.itertuples()]+[(day,"","matched") for day in candidates]
    warm=np.full(len(sy),len(ds));cheap=np.zeros((len(sy),len(pairs)),bool)
    times=ds.get_indexer(pd.to_datetime([r[0] for r in pairs]))
    for j in range(len(sy)):
        v=np.flatnonzero(p["volume"][j]>0)
        if len(v)>=100:warm[j]=v[99]
        if len(v):
            rc=np.rint(100*raw[v,j]*p["close"][j,v]/p["open"][j,v])
            limit=pd.Series(rc,index=v).rolling(20,min_periods=1).min()
            cheap[j]=limit.reindex(times-1,method="ffill").le(100).to_numpy()
    for k,((day,announcement,kind),t) in enumerate(zip(pairs,times)):
        if day in calculated:continue
        calculated.add(day);eligible=(warm<t)&(p["volume"][:,t-1]>0)
        j=np.flatnonzero(eligible);op=p["open"][j,t];rawop=raw[t,j]
        valid=p["volume"][j,t]>0;previous=p["close"][j,t-1]
        locked=valid&(np.abs(p["high"][j,t]-p["low"][j,t])<1e-9)&(op>1.047*previous)
        buy=valid&~locked&~cheap[j,k]&(rawop>0)
        qty=np.zeros(len(j));qty[buy]=np.floor(100000/(rawop[buy]*100*1.001))*100
        qty=np.where(qty>=np.where(np.char.startswith(sy[j].astype(str),"688"),200,100),qty,0)
        buy&=qty>0;value=np.where(buy,qty*np.nan_to_num(rawop),0.)
        cash=np.where(buy,100000-value-np.maximum(5.,.001*value),100000.)
        more=buy&(cash<0);qty[more]-=100
        # Minimum commission can matter for low budgets, but at full 100k a positive lot that fits is above the fee floor near the boundary.
        assert not more.any()
        gap=op[valid]/previous[valid]-1
        for h in (1,5,10,20):
            end=t+h
            if end>=len(ds) or ds[end]>pd.Timestamp("2025-12-31"):continue
            ix=np.arange(t,end+1);available=p["volume"][np.ix_(j,ix)]>0
            lastpos=ix[len(ix)-1-np.argmax(available[:,::-1],axis=1)]
            last=p["close"][j,lastpos];last=np.where(p["flags"][j,end]==2,0.,last)
            was=np.where(available[:,:-1],np.arange(h),-1).max(axis=1)
            last_pre=p["close"][j,t+np.maximum(0,was)]
            can=available[:,-1]&~((abs(p["high"][j,end]-p["low"][j,end])<1e-9)&(p["open"][j,end]<last_pre*.953))
            mark=np.where(can,p["open"][j,end],last)
            gross=np.zeros(len(j));gross[buy]=value[buy]*mark[buy]/op[buy]
            fees=np.where(can&buy,np.minimum(gross,np.maximum(5.,gross*.001)),0.)
            ret=(cash+gross-fees)/100000-1
            assert np.isfinite(ret).all()
            rows.append(dict(kind=kind,announcement=announcement,entry=day,exit_market=core.date[end],horizon=h,n=len(j),
                        no_buy=(~buy).sum(),marked_not_sold=(buy&~can).sum(),gap=np.median(gap),median=np.median(ret),
                        mean=ret.mean(),win=(ret>1e-10).mean()))
    table=pd.DataFrame(rows)
    table[table.kind=="actual"].to_csv(HERE/"per_event.csv",index=False,encoding="utf-8-sig")
    table.to_parquet(OUT/"all_entry_outcomes.parquet",index=False)
    print("Evaluated",len(calculated),"unique event/control market dates.",flush=True)


def matching():
    ds,mkt,core=inputs();o=pd.read_csv(HERE/"trade_dates.csv");actual=ds.get_indexer(pd.to_datetime(o.entry));rng=np.random.default_rng(1193521)
    breadth=mkt.breadth.shift().to_numpy();five=core["index"].pct_change(5).shift().to_numpy();valid=np.arange(len(ds))
    tape=np.zeros(len(ds),np.uint64);rows=[]
    for seed in range(REPS):
        chosen=[]
        for t in actual:
            pool=valid[(ds.year==ds[t].year)&(ds>=pd.Timestamp("2008-03-01"))&(ds<=pd.Timestamp("2025-12-31"))&
                       np.isfinite(five)&(np.min(np.abs(valid[:,None]-actual[None,:]),axis=1)>10)]
            if chosen:pool=pool[~np.isin(pool,chosen)]
            dist=np.abs(breadth[pool]-breadth[t])/.10+np.abs(five[pool]-five[t])/.025+.25*(ds.dayofweek[pool]!=ds.dayofweek[t])
            top=pool[np.argsort(dist,kind="stable")[:16]]
            k=int(rng.choice(top));chosen.append(k);tape[k]|=np.uint64(1<<seed)
            rows.append(dict(seed=seed,entry=core.date[t],control=core.date[k],match_distance=dist[pool==k][0]))
        assert len(set(chosen))==len(actual)
    pd.DataFrame(rows).to_csv(OUT/"matched_dates.csv",index=False);schedule(core,tape,"placebo")


def main():
    if "--match" in sys.argv:
        matching();event_returns()
        with ThreadPoolExecutor(max_workers=2) as ex:rows=[r for g in ex.map(lambda x:run(x,"placebo",REPS),PERIODS) for r in g]
        pd.DataFrame(rows).to_csv(HERE/"placebo_wallets.csv",index=False,encoding="utf-8-sig")
    else:
        prepare()
        with ThreadPoolExecutor(max_workers=2) as ex:rows=[r for g in ex.map(run,PERIODS) for r in g]
        pd.DataFrame(rows).to_csv(HERE/"results.csv",index=False,encoding="utf-8-sig")


if __name__=="__main__":main()
