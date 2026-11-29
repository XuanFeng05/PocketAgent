import numpy as np
import pandas as pd
from research import OUT,HERE,dump
from study import loadpan


def main():
    names,dates,p=loadpan("all")
    a=dates.searchsorted("2022");b=dates.searchsorted("2025-12-31",side="right")
    results=pd.read_parquet(OUT/"long_main.parquet",filters=[("account","==","alone")]).set_index(["symbol","rule","mode"])
    stocks=["002290.SZ","688599.SH","000001.SZ","600734.SH","300750.SZ","600036.SH"]
    checks=0;err=0.
    for kind,file in [("auction","auction_trades"),("pull","events")]:
        log=pd.read_csv(OUT/f"{file}_main.csv",parse_dates=["entry"])
        for s in stocks:
            j=list(names).index(s);entries=set(log[log.symbol==s].entry)
            f=pd.DataFrame({k:p[k][j] for k in p},index=dates)
            q=f.volume>0;lows=f.loc[q,"low"].rolling(20).min().shift().reindex(dates)
            frames=[(day,row.open,row.high,row.low,row.close,row.volume,row.flags,lows.loc[day])
                    for day,row in zip(dates[a:b],f.iloc[a:b].itertuples())]
            for days,label in [(20,"days20"),(60,"days60"),(120,"days120"),(120,"channel"),(120,"trailing")]:
                for mode in range(3):
                    cash=1.;units=0.;dd=0.;peak=1.;mark=0.;high_close=0.;held=0;stale=99999
                    force=False;buys=0;fee=.002 if mode==1 else .001
                    for day,o,h,l,c,vol,flag,low20 in frames:
                        ok=vol>0;had=units>0
                        flat=mode==2 and ok and mark>0 and abs(h-l)<1e-9
                        if had and (flag==2 or (force and ok and not(flat and o<.953*mark))):
                            cash=0. if flag==2 else units*o*(1-fee);units=0.;force=False
                        if not had and ok and cash>0 and day in entries and not(flat and o>1.047*mark):
                            entry=o;units=cash/(o*(1+fee));cash=0.;held=0;high_close=entry;buys+=1
                        if units and ok:
                            held+=1;high_close=max(high_close,c)
                            force|=held>=days
                            if label=="channel":force|=c<low20
                            if label=="trailing":force|=c<=entry*.92 or (high_close>=entry*1.10 and c<=high_close*.9)
                        if ok:mark=c;stale=0
                        else:
                            stale+=1
                            if flag==2:mark=0.
                        nav=cash+units*(0. if mode==2 and stale>=60 else mark)
                        peak=max(peak,nav);dd=max(dd,1-nav/peak)
                    ref=results.loc[(s,kind+"_"+label,mode)]
                    dif=max(abs(nav-ref.nav),abs(dd-ref.mdd));err=max(err,dif)
                    assert dif<1e-10 and buys==ref.buys,(s,label,mode,dif,buys,ref.buys)
                    checks+=1
    dump(HERE/"long_independent.json",dict(cases=checks,max_error=err))
    print(checks,"longer holding ledgers matched.")


if __name__=="__main__":main()
