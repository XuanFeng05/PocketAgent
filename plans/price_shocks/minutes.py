"""Replay conditional orders using complete local five-minute days, strictly after observing a bar."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from shocks import HERE,OUT,BASE,J,load,calendar_mask
from data import DATA

SLOTS=np.r_[np.arange(9*60+35,11*60+31,5),np.arange(13*60+5,15*60+1,5)]


def process(task):
    name,j,dayfile,minfile,ds,p,mask,ordinary_days=task
    bars=pd.read_parquet(minfile,columns=["datetime","open","high","low","close","volume"]).sort_values("datetime")
    stamps=pd.DatetimeIndex(bars.datetime);dates=stamps.normalize()
    unique,starts,counts=np.unique(dates.to_numpy(),return_index=True,return_counts=True)
    complete=counts==48;chosen=starts[complete,None]+np.arange(48);times=np.asarray(stamps.hour*60+stamps.minute)
    unique=unique[complete];valid=(times[chosen]==SLOTS).all(1)
    chosen=chosen[valid];unique=unique[valid]
    dates=pd.DatetimeIndex(unique);ts=ds.get_indexer(dates);keep=ts>0;ts=ts[keep];dates=dates[keep];chosen=chosen[keep]
    totals=dict(symbol=name,seen=len(counts),grid=len(chosen),ohlc=0,volume_ok=0,ordinary=0)
    if not len(ts):return totals,pd.DataFrame(),[]
    raw=pd.read_parquet(dayfile,columns=["datetime","open","high","low","close","volume"]).set_index("datetime").reindex(ds)
    arrays={col:bars[col].to_numpy()[chosen] for col in ("open","high","low","close","volume")}
    op=arrays["open"];hi=arrays["high"];lo=arrays["low"];cl=arrays["close"];v=arrays["volume"]
    match=np.ones(len(ts),bool)
    for col,arr in [("open",op[:,0]),("high",hi.max(1)),("low",lo.min(1)),("close",cl[:,-1])]:
        match &= np.isclose(arr,raw[col].to_numpy()[ts],atol=.0001,rtol=1e-10)
    volok=np.isclose(v.sum(1),raw.volume.to_numpy()[ts],atol=100,rtol=.002)
    totals["ohlc"]=int(match.sum());totals["volume_ok"]=int((match&volok).sum())
    pr=p["close"][j];good=p["volume"][j]>0
    match&=good[ts]&good[ts-1]&ordinary_days[ts]&(np.cumsum(good)[ts-1]>=100)
    totals["ordinary"]=int(match.sum());R=raw.close.to_numpy()
    valid_raw=(raw.volume>0)&np.isfinite(raw.close)
    factors=np.divide(raw.open.to_numpy(),p["open"][j],out=np.full(len(ds),np.nan),where=good)
    match &= np.isclose(factors[ts],factors[ts-1],atol=1e-7,rtol=1e-6)
    if not match.any():return totals,pd.DataFrame(),[]
    volume_ref=raw.loc[valid_raw,"volume"].rolling(20).median().reindex(ds).ffill().shift().to_numpy()
    old_price=pd.Series(np.where(good,pr,np.nan)).ffill().shift().to_numpy()
    down=good & (abs(p["high"][j]-p["low"][j])<1e-9) & (p["open"][j]<.953*old_price)
    sellable=np.flatnonzero(good&~down)
    last_valid=np.flatnonzero(good)
    mark_end=0. if not len(last_valid) or len(ds)-1-last_valid[-1]>=60 or p["flags"][j,-1]==2 else pr[last_valid[-1]]
    rows=[];coverage=[];minimum=2 if name.startswith("688") else 1
    for k in np.flatnonzero(match):
        t=ts[k];previous=R[t-1];signal_cents=int(round(previous*100))
        trigger=((signal_cents*105+99)//100)/100;limit=int(np.floor(trigger*101+1e-8))/100
        hits=np.flatnonzero(hi[k]>=trigger-1e-9)
        price_scale=pr[t]/R[t];day_high=hi[k].max()
        fut=np.searchsorted(sellable,t+1)
        complete_exit=fut<len(sellable)
        sell=sellable[fut] if complete_exit else -1
        nextopen=p["open"][j,sell] if complete_exit else mark_end
        nextclose=pr[sell] if complete_exit else mark_end
        in_data=t<len(ds)-1
        def observation(key,slot,cap,daily_proxy=False):
            after=slot+1
            rate=120 if name.startswith("688") or (name.startswith("30") and ds[t]>=pd.Timestamp("2020-08-24")) else 110
            ceiling=(signal_cents*rate+50)//100/100
            cap=min(cap,ceiling-.01)
            if cap<=0:return
            if after<48:
                # A posted limit is not evidence of a fill in a locked or empty bar.
                block=(v[k,after:]<=0)|((abs(hi[k,after:]-lo[k,after:])<1e-9)&(op[k,after:]>previous*1.047))
                auction=(op[k,after:]<=cap+1e-9)&~block
                price=op[k,after] if auction[0] else np.nan
                later=np.flatnonzero(~block&((lo[k,after:]<cap-1e-7)|auction))
                day_price=(min(op[k,after+later[0]],cap) if len(later) else np.nan)
            else:price=day_price=np.nan
            # Odd lot and minimum commission also apply to these isolated 100k probes.
            qty=int(100000/(cap*1.001*100))*100
            if qty>0 and qty*cap+max(5.,qty*cap*.001)>100000+1e-7:qty-=100
            if qty<100*minimum:qty=0
            def realized(px,mark):
                if not np.isfinite(px) or not qty or not in_data:return np.nan
                v=px*qty;receipt=mark/price_scale*qty
                return (receipt-(min(receipt,max(5.,.001*receipt)) if complete_exit else 0.))/(v+max(5.,v*.001))-1.
            rows.append(dict(symbol=name,date=ds[t],rule=key,trigger_slot=slot,daily_proxy=daily_proxy,
                          final_high_close=cl[k,-1]>=day_high-.1*(day_high-lo[k].min())-1e-9,
                          next_bar_fill=np.isfinite(price),day_fill=np.isfinite(day_price),fundable=qty>0,
                          covered_exit=complete_exit,open_net=realized(price,nextopen),day_open_net=realized(day_price,nextopen),
                          close_net=realized(price,nextclose),price_vs_cap=price/cap-1 if np.isfinite(price) else np.nan))
        if op[k,0]<trigger-1e-9 and len(hits):
            for key,bit in [("any5",0),("near5",1),("tight5",2)]:
                if mask[j,t]&(1<<bit):
                    observation(key,hits[0],limit,day_high>limit+1e-7)
        if volok[k] and np.isfinite(volume_ref[t]):
            for slot,label in [(11,"1030"),(41,"1430")]:
                # 14:30 is the 18th afternoon bar, after the 24 morning bars.
                assert SLOTS[slot] in (630,870)
                current=cl[k,slot];top=hi[k,:slot+1].max();bottom=lo[k,:slot+1].min()
                if current>=previous*1.07-1e-9 and top>bottom:
                    hard=top-.1*(top-bottom)
                    cap=int(np.floor(current*100*1.005+1e-8))/100
                    observation(label+"_gain",slot,cap)
                    if current>=hard-1e-9:
                        observation(label+"_strong",slot,cap)
                        if v[k,:slot+1].sum()>=1.5*volume_ref[t]:
                            observation(label+"_volume",slot,cap)
        coverage.append(ds[t])
    return totals,pd.DataFrame(rows),coverage


def main():
    names,dates,p=load(BASE/"lifetime");mask=np.load(OUT/"intraday_bits.npy",mmap_mode="r")
    u=pd.read_csv(J/"universe.csv").set_index("symbol")
    with duckdb.connect(str(DATA/"market_catalog.duckdb"),read_only=True) as c:
        mins=c.execute("select symbol,shard_path from market_shards where freq='5min' and adjust='none' and status='completed'").fetchdf().set_index("symbol")
    assert dates.is_unique and mins.index.is_unique and u.index.is_unique
    dates.get_indexer(dates[:1])  # finish construction of the shared immutable lookup before worker threads
    allowed=calendar_mask(dates)
    jobs=[(s,i,DATA/u.at[s,"source"],DATA/mins.at[s,"shard_path"],dates,p,mask,allowed) for i,s in enumerate(names) if s in mins.index]
    groups=[];meta=[];dates_count={}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i,(counts,table,days) in enumerate(pool.map(process,jobs)):
            meta.append(counts)
            if not table.empty:groups.append(table)
            for d in days:dates_count[d]=dates_count.get(d,0)+1
            if i%1000==999:print(i+1,flush=True)
    info=pd.DataFrame(meta);detail=pd.concat(groups,ignore_index=True);detail.to_parquet(OUT/"minute_observations.parquet",index=False)
    info.to_parquet(OUT/"minute_coverage_by_code.parquet",index=False)
    pd.DataFrame([dict(shards=len(info),codes_with_reconciled=(info.ohlc>0).sum(),**{f:int(info[f].sum()) for f in ["seen","grid","ohlc","volume_ok","ordinary"]},
                       first=str(min(dates_count).date()),last=str(max(dates_count).date()))]).to_csv(HERE/"minute_coverage.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(sorted(dates_count.items()),columns=["date","good_stocks"]).to_csv(HERE/"minute_dates.csv",index=False,encoding="utf-8-sig")
    rows=[]
    for key,g in detail.groupby("rule"):
        slices={"all":g}
        if key.endswith("5"):
            slices.update(daily_would_fill=g[g.daily_proxy],daily_no_fill=g[~g.daily_proxy],closed_high=g[g.final_high_close],other_close=g[~g.final_high_close])
        for label,s in slices.items():
            if s.empty:continue
            for year,z in [("all",s),*s.groupby(s.date.dt.year)]:
                returns=z.open_net.dropna()
                rows.append(dict(rule=key,cohort=label,year=year,observations=len(z),stocks=z.symbol.nunique(),dates=z.date.nunique(),
                       next_bar_rate=z.next_bar_fill.mean(),later_or_open=z.day_fill.mean(),last_bar=int((z.trigger_slot==47).sum()),
                       usable=len(returns),median_next_open=returns.median() if len(returns) else None,
                       mean_next_open=returns.mean() if len(returns) else None,share_positive=(returns>0).mean() if len(returns) else None,
                       equal_date=z.groupby("date").open_net.median().mean(),median_next_close=z.close_net.median(),
                       median_if_day_order=z.day_open_net.median()))
    pd.DataFrame(rows).to_csv(HERE/"minute_results.csv",index=False,encoding="utf-8-sig")
    print("Reviewed",len(jobs),"local minute shards.",flush=True)


if __name__=="__main__":main()
