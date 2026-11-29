"""Independent order scheduling, volatility estimates and cash accounting on selected stocks."""
import numpy as np
import pandas as pd
from study import HERE,OUT,BASE,J,dump,loadpan
from gap_stress import environment,timeline


def reference(frame,actions,wash,dates,weights,mode,rule,raw):
    cash=100000.;units=entry=0.;equity=peak=100000.;dd=0.
    buys=sells=age=0;stale=10000;mark=0;pending=False;kind=None
    anchor=False;start=dates.searchsorted("2022");end=dates.searchsorted("2025-12-31",side="right")
    fee_rate=.002 if mode==1 else .001;lots=mode==3
    def fee(v):return min(v,max(5. if lots else 0.,fee_rate*v))
    for t,(o,h,l,c,v,flag) in enumerate(frame[:end]):
        valid=v>0;previous=mark
        if valid:mark=c;stale=0
        else:
            stale+=1
            if flag==2:mark=0.
        if t<start:continue
        was=units>0
        up=mode>=2 and valid and abs(h-l)<1e-9 and previous>0 and o>1.047*previous
        down=mode>=2 and valid and abs(h-l)<1e-9 and previous>0 and o<.953*previous
        price=None
        if was:
            pending|=bool(kind=='h' and actions[t]==-1)
            if flag==2:price=0.
            elif valid:
                gap=kind=='p' and (o<=entry*.92 or o>=entry*1.06)
                if pending or gap:
                    if not down:price=o
                    elif kind=='p' and o<=entry*.92:pending=True
                elif kind=='p' and l<=entry*.92:
                    if down:pending=True
                    else:price=entry*.92
                elif kind=='p' and h>=entry*1.06 and not down:price=entry*1.06
            if price is None and kind=='h' and actions[t]==-2:
                if valid and not down:price=c
                else:pending=True
        if price is not None:
            val=units*price;cash+=val-fee(val);units=0.;pending=False;sells+=1
        if not was and anchor and valid and not up and (actions[t]>0 or (wash[t-1] and frame[t-1,4]>0)):
            risk=weights[t]
            if rule=='full':w=1.
            elif rule=='half':w=.5
            elif rule=='three_quarters':w=.75
            else:
                w=min(1.,(.04 if rule=='vol4' else .06)/max(1e-12,risk))
                if rule=='draw':w*=max(0,1-(1-cash/peak)/.15)
                if rule=='cushion':w=min(w,max(0.,8*(1-.85*peak/max(1e-15,cash))))
            budget=cash*w;px=c if actions[t]==2 else o;val=budget/(1+fee_rate)
            if lots and val>0:
                step=100*raw[t]*(c/o if actions[t]==2 else 1.)
                n=int(val/step)
                if n and n*step+fee(n*step)>budget+1e-7:n-=1
                if n<(2 if reference.code.startswith("688") else 1):val=0.
                else:val=n*step
            if val>1e-8:
                cash-=val+fee(val);units=val/px;entry=px;buys+=1;age=0;kind="h" if actions[t]>0 else "p"
                pending=kind=="p" and l<=entry*.92
        if valid and units:
            age+=1
            if kind=="p" and age>=10:pending=True
        equity=cash+units*(0 if mode>=2 and stale>=60 else mark)
        peak=max(peak,equity);dd=max(dd,1-equity/peak)
        if valid and weights[t]>=0:anchor=True
    return equity/1e5,dd,buys,sells


def main():
    sy,dates,p=loadpan("all");raw=np.load(J/"indicator_selection/raw_open.npy",mmap_mode="r")
    actions=pd.read_csv(OUT/"budget_present.txt",sep=" ");wash=pd.read_csv(BASE/"market.txt",sep=" ").wash.to_numpy()
    stored=pd.read_parquet(OUT/"budget_main.parquet")
    symbols=["002290.SZ","000001.SZ","600036.SH","688599.SH","000697.SZ","600734.SH","300750.SZ","601398.SH"]
    checks=0;err=0.
    for symbol in symbols:
        j=list(sy).index(symbol);reference.code=symbol
        frame=np.stack([p[k][j] for k in ["open","high","low","close","volume","flags"]],axis=1)
        ok=frame[:,4]>0;ret=pd.Series(frame[ok,3],index=dates[ok]).pct_change()
        hist={}
        for n in [20,60]:
            risk=ret.rolling(n).std().mul(np.sqrt(10)).reindex(dates).ffill().shift().to_numpy()
            risk[np.cumsum(ok)<100]=-1.
            hist[n]=risk
        for row in stored[stored.symbol==symbol].itertuples():
            ref=reference(frame,actions[row.rule].to_numpy(),wash,dates,hist[60 if row.sizing=="slow" else 20],row.mode,row.sizing,raw[j])
            error=max(abs(ref[0]-row.nav),abs(ref[1]-row.mdd))
            assert error<1e-8 and ref[2:]==(row.buys,row.sells),(symbol,row.rule,row.sizing,row.mode,ref,row)
            err=max(err,error);checks+=1
    dump(HERE/"budget_checks.json",dict(accounts=checks,max_error=err));print(checks,err)


if __name__=="__main__":main()
