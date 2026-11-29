"""Independent pandas indicators and share/cash accounting, including T+1 close orders."""
import numpy as np
import pandas as pd

from research import HERE,OUT,BASE,PREVIOUS,dump
from gap_stress import source_for,run_calendar,panic_curve

PULL=("turn5","shock5","bid5","high_volume","low_volume","overnight","intraday",
      "weak_market","momentum","turn2","turn10","turn_bracket")
AUCTION=("auction2_close","auction2_open","day2_close","day2_open","unconditional_open",
         "auction4_close","auction_any","auction_trend","auction_improved","mon_wed","panic_auction","auction_third")


def features(stock,climate,start):
    dates=stock.index
    daily=stock[stock.volume.gt(0)].copy()
    close=daily.close
    trend=close.gt(close.rolling(60).mean())
    recent_volume=daily.volume.rolling(3).mean()
    volume_ratio=recent_volume/daily.volume.rolling(20).mean().shift(3)
    over=np.log(daily.open/close.shift()).rolling(3).sum()
    intra=np.log(close/daily.open).rolling(3).sum()
    excess=(close/close.shift(3)).reindex(dates)/((1+climate.ew_return).rolling(3).apply(np.prod,raw=True))
    consecutive=stock.volume.gt(0).rolling(4).sum().eq(4)
    priortrend=trend.shift(3).reindex(dates).eq(True)
    current=stock.volume.gt(0)&stock.volume.gt(0).cumsum().ge(100)
    anchor=np.flatnonzero(current&(dates>=start))[0]
    ordinary=~(((dates.strftime("%m-%d")>="01-15")&(dates.strftime("%m-%d")<="03-15"))|
               ((dates.strftime("%m-%d")>="09-20")&(dates.strftime("%m-%d")<="10-20")))
    qualify=(priortrend & consecutive & ordinary & (np.arange(len(dates))>=anchor))
    down=(qualify & excess.le(.94)).to_numpy();up=(qualify & excess.ge(1.06)).to_numpy()
    rising=(close/close.shift()).reindex(dates)
    confirm=(rising.gt(1)&rising.gt(1+climate.ew_return)).to_numpy()
    broad=climate.breadth.ge(.5).to_numpy();valid=stock.volume.gt(0).to_numpy()
    vol=volume_ratio.reindex(dates).to_numpy();overnight=(over<intra).reindex(dates).eq(True).to_numpy()
    signals={k:np.zeros(len(dates),bool) for k in PULL}
    last={k:-100 for k in PULL};watch={True:None,False:None}
    for t in range(anchor,len(dates)):
        if not valid[t] or not ordinary[t]:
            watch={True:None,False:None}
            continue
        strong=bool(broad[t]);old=watch[strong];fires=set()
        if old is not None and t-old<=3 and confirm[t] and consecutive.iloc[t]:
            if strong:
                fires.update(("turn5","bid5","turn2","turn10","turn_bracket"))
                if vol[old]>=1.5:fires.add("high_volume")
                if vol[old]<=1.:fires.add("low_volume")
                fires.add("overnight" if overnight[old] else "intraday")
            else:fires.add("weak_market")
            watch[strong]=None
        if down[t]:
            watch[strong]=t
            if strong:fires.add("shock5")
        if up[t] and strong:fires.add("momentum")
        for k in fires:
            if t-last[k]>10:
                last[k]=t;signals[k][t]=True
    return signals,ordinary,trend.reindex(dates).eq(True).to_numpy(),anchor


def simulate(data,market,flags,normal,trend,anchor,start,end,rule,mode,rotate):
    is_auction=rule in AUCTION
    q=0.;cash=1.;prior=0.;stale=9999;age=0;reason="";forced=False;entry=0.
    fee=0. if mode==3 else .002 if mode==1 else .001
    market_breadth,market_up,panic=market
    buys=0;values=[]
    for i in range(start,end):
        o,h,l,c,v,cut,dow=data[i]
        good=v>0;old=q>0
        lock=mode==2 and good and np.isclose(h,l,atol=1e-9,rtol=0) and prior>0
        lower=lock and o<prior*.953;upper=lock and o>prior*1.047
        exit_px=None
        if old:
            if cut==2:exit_px=0.
            elif good:
                if reason=="auc":
                    age+=1
                    horizon=3 if rule=="auction_third" else 2
                    if age>=horizon and not lower:exit_px=o if rule in ("auction2_open","day2_open") else c
                else:
                    bracket=reason=="panic" or rule=="turn_bracket"
                    stop=entry*(1-.08);take=entry*(1+.06)
                    if forced or (bracket and (o<=stop or o>=take)):
                        if not lower:exit_px=o
                        elif bracket and o<=stop:forced=True
                    elif bracket and l<=stop:
                        if lower:forced=True
                        else:exit_px=stop
                    elif bracket and h>=take and not lower:exit_px=take
        if exit_px is not None:
            cash=q*exit_px*(1-fee);q=0.;forced=False
        if not old and good and not upper and cash>0 and i>anchor:
            yesterday=data[i-1]
            priority=rotate and yesterday[4]>0 and panic[i-1]
            px=None
            if priority:px=o;reason="panic"
            elif normal[i] and normal[i-1] and yesterday[4]>0:
                if is_auction:
                    broad=market_breadth[i-1]>=.5
                    gate=(not broad and market_up[i-1]<=.2) if rule=="panic_auction" else True if rule in ("mon_wed","auction_any") else broad
                    if rule=="mon_wed":gate=gate and dow in (0,2)
                    if rule=="auction_trend":gate=gate and trend[i-1]
                    bid=prior*(.96 if rule=="auction4_close" else .98)
                    if gate:
                        if rule in ("unconditional_open","mon_wed") or o<=bid*(.995 if rule=="auction_improved" else 1.)*(1+1e-12):px=o
                        elif rule.startswith("day2") and l<bid*(1-1e-10):px=bid
                    reason="auc"
                elif flags[rule][i-1]:
                    bid=prior*.985
                    if rule!="bid5":px=o
                    elif o<=bid or l<bid*(1-1e-10):px=min(o,bid)
                    reason="pull"
            if px is not None:
                entry=px;q=cash/(px*(1+fee));cash=0.;buys+=1
                age=int(reason=="auc");forced=(reason=="panic" or rule=="turn_bracket") and l<=entry*(1-.08)
        if q and good and reason!="auc":
            age+=1
            days=10 if reason=="panic" or rule in ("turn_bracket","turn10") else 2 if rule=="turn2" else 5
            forced|=age>=days
        if good:prior=c;stale=0
        else:
            stale+=1
            if cut==2:prior=0.
        values.append(cash+q*(0. if mode==2 and stale>=60 else prior))
    return np.array(values),buys


def main():
    inputs=source_for("main");sy,dates,p=inputs[:3]
    begin=dates.searchsorted("2022");end=dates.searchsorted("2025-12-31",side="right")
    market=pd.read_csv(BASE/"market.txt",sep=" ").set_index(dates)
    market_arrays=[market[k].to_numpy() for k in ["breadth","rising","wash"]]
    cal=pd.read_csv(PREVIOUS/"before_present.txt",sep=" ").nat_pre_both.to_numpy()
    tickers=["002290.SZ","688599.SH","000001.SZ","600036.SH","600734.SH","000697.SZ","300750.SZ","601398.SH"]
    j=np.array([list(sy).index(name) for name in tickers])
    sliced=(sy[j],dates,{k:a[j,:] for k,a in p.items()},inputs[3][j,:],inputs[4],inputs[5],inputs[6][j])
    baselines={}
    for mode in range(4):
        if mode==3:continue
        hh,_,_=run_calendar(sliced,"2022","2025-12-31",cal,mode)
        pa,_=panic_curve(sliced,"2022","2025-12-31",mode,100000.)
        baselines[mode]=(hh,pa)
    all_books=[pd.read_parquet(OUT/f"{prefix}main.parquet").set_index(["symbol","rule","mode","account"])
               for prefix in ("","auction_")]
    errors=[];prefixes=0
    for idx,name in enumerate(tickers):
        f=pd.DataFrame({k:sliced[2][k][idx] for k in sliced[2]},index=dates)
        flags,normal,trend,anchor=features(f,market,"2022")
        cut=dates.get_loc("2024-05-10")+1
        short=features(f.iloc[:cut],market.iloc[:cut],"2022")[0]
        for k in flags:np.testing.assert_array_equal(flags[k][:cut],short[k]);prefixes+=1
        data=np.column_stack([f[k] for k in ("open","high","low","close","volume","flags")]+[dates.dayofweek])
        for projects,rules in enumerate((PULL,AUCTION)):
            results=all_books[projects]
            for mode in range(4 if projects else 3):
                for rule in rules:
                    for account in ["alone","rotated"]:
                        if mode==3 and account=="rotated":continue
                        path,buys=simulate(data,market_arrays,flags,normal,trend,anchor,begin,end,rule,mode,account=="rotated")
                        row=results.loc[(name,rule,mode,account)]
                        if account=="alone":assert row.buys==buys,(name,rule,mode,buys,row.buys)
                        else:path=.5*(path+baselines[mode][0][:,idx])
                        dd=np.max(1-path/np.maximum.accumulate(np.r_[1.,path])[1:])
                        error=max(abs(path[-1]-row.nav),abs(dd-row.mdd))
                        assert error<2e-6,(name,rule,mode,account,error,row.nav,path[-1])
                        errors.append(error)
    dump(HERE/"audit.json",dict(stock_accounts=len(errors),indicator_prefixes=prefixes,max_absolute_error=max(errors)))
    print(len(errors),"independent share ledgers",max(errors))


if __name__=="__main__":main()
