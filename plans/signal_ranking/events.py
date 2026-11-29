"""Create signal-time features and hypothetical trades, including unfunded candidates."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"indicator_selection"))
from data import J,R,OUT as PRIOR,loadpan,dump,sha,STOPS
from formation import neutral_order

OUT=J/"signal_ranking"
OUT.mkdir(exist_ok=True)
FEATURES=["weekly_ema13_slope","weekly_ema26_slope","ema26_distance","efi2_change","volatility","amount_ratio","quarter_rank"]


def completed_weeks(dates):
    table=pd.read_parquet(R/"runtime_layer/data/market_parts/_global/trade_calendar.parquet")
    sessions=pd.DatetimeIndex(table.loc[table.is_trading_day,"date"]).as_unit("ns")
    idx=sessions.get_indexer(dates)
    assert (idx>=0).all() and idx[-1]+1<len(sessions)
    return dates.to_period("W-SUN")!=sessions[idx+1].to_period("W-SUN")


def features(prices,volume,amount,dates,weeks,week_end):
    daily=pd.DataFrame(prices,index=dates)
    daily["volume"]=volume
    d=daily[daily.volume>0].copy()
    close=d.close
    tr=np.maximum(d.high-d.low,np.maximum(abs(d.high-close.shift()),abs(d.low-close.shift())))
    atr=tr.rolling(14).mean()
    force=close.diff()*d.volume
    efi=force.ewm(span=2,adjust=False).mean()
    amt=pd.Series(amount,index=dates).reindex(d.index)
    out=pd.DataFrame(index=dates)
    out["ema26_distance"]=(close-close.ewm(span=26,adjust=False).mean())/atr
    out["efi2_change"]=efi.diff()/force.abs().rolling(20).mean()
    out["volatility"]=close.pct_change().rolling(20).std()
    out["amount_ratio"]=np.log(amt.rolling(5).mean()/amt.rolling(20).mean())
    wk=pd.Series(weeks,index=dates)
    week_close=close.groupby(wk.reindex(d.index)).last()
    ends=pd.Series(dates[week_end],index=weeks[week_end])
    week_close=week_close.reindex(ends.index).dropna()
    for span in (13,26):
        slope=week_close.ewm(span=span,adjust=False).mean().pct_change()
        slope.index=pd.DatetimeIndex(ends.loc[slope.index])
        out[f"weekly_ema{span}_slope"]=slope.reindex(dates).ffill()
    return out[FEATURES[:-1]].replace([np.inf,-np.inf],np.nan)


def payoff(t,j,pan,signal,end,rule=2):
    o,h,l,c,v=[pan[key][j] for key in ("open","high","low","close","volume")]
    if not v[t]>0:return -1,np.nan,np.nan,"unfilled"
    entry=o[t];stop=(1-STOPS[rule])*entry if STOPS[rule] else -np.inf
    force=l[t]<=stop;exit_signal=signal[t,j,rule]<0
    def net(px):return px/entry*.999/1.001-1
    for i in range(t+1,end+1):
        if pan["flags"][j,i]==2:return i,-1.,-1.,"writeoff"
        if not v[i]>0:continue
        if force or exit_signal or o[i]<=stop:return i,net(o[i]),net(o[i]),"open"
        if l[i]<=stop:return i,net(stop),net(stop),"stop"
        exit_signal=signal[i,j,rule]<0
    last=np.flatnonzero(v[t:end+1]>0)[-1]+t
    return -1,np.nan,c[last]/(entry*1.001)-1,"open_end"


def make(rule=2,pool=100,filename="events.parquet"):
    sy,dates,pan=loadpan("all");nt=len(dates);n=len(sy)
    sig=np.memmap(PRIOR/"full_signals.bin",dtype="i1",mode="r",shape=(nt,n,6))
    amount=np.load(PRIOR/"amount.npy",mmap_mode="r")
    tape=pd.read_csv(PRIOR/"sessions.txt",sep=" ",header=None,names=["date","q","gate","week"])
    snapshots=pd.read_parquet(PRIOR/"features.parquet")
    neutral=neutral_order(sy,1);rows=[]
    for q,g in snapshots.groupby("t"):
        ids=g.j.to_numpy();ids=ids[np.lexsort((neutral[ids],-g.low_vol.to_numpy()))[:pool]]
        days=np.flatnonzero(tape.q.to_numpy()==q)
        for rank,j in enumerate(ids,1):
            for t in days[sig[days-1,j,rule]>0]:
                end,ret,terminal,status=payoff(t,j,pan,sig,nt-1,rule)
                rows.append((t,t-1,j,str(sy[j]),rank,end,ret,terminal,status))
    d=pd.DataFrame(rows,columns=["t","signal","j","symbol","rank","exit","net","terminal","status"]).sort_values(["t","rank"]).reset_index(drop=True)
    values=np.full((len(d),len(FEATURES)-1),np.nan)
    ends=completed_weeks(dates)
    for j,g in d.groupby("j"):
        p={k:pan[k][j] for k in ("high","low","close")}
        f=features(p,pan["volume"][j],amount[j],dates,tape.week.to_numpy(),ends)
        values[g.index]=f.to_numpy()[g.signal]
    d[FEATURES[:-1]]=values
    d["quarter_rank"]=d["rank"]/20
    d["date"]=dates[d.t].strftime("%Y-%m-%d");d["year"]=dates[d.t].year
    d.to_parquet(OUT/filename,index=False)
    print("events / top 20",len(d),int((d["rank"]<=20).sum()),"missing feature rows",d[FEATURES].isna().any(axis=1).sum(),flush=True)
    return d


if __name__=="__main__":make()
