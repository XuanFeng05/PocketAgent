"""Independent pandas indicators and scalar trade ledger for a sample of the stock accounts."""
import json

import numpy as np
import pandas as pd

from ma60_audit import J,OUT,prices,audit_case,loadpan
from run import PERIODS

STOPS={"long_ma":.10,"dual_ma":0.,"macd":.05,"short_ma":.05,"boll":.10,"kdj":.05,
       "boll_trend":.10,"macd_no_stop":0.,"boll_no_stop":0.}


def signals(raw):
    f=raw.loc[raw.volume.gt(0)]
    c=f.close
    def cross(x,scale):
        side=np.sign(x.where(x.abs()>1e-12*np.maximum(1.,scale),0.))
        prev=side.shift(1)
        return ((side>0)&(prev<=0)).astype(int)-((side<0)&(prev>=0)).astype(int)
    avg=c.rolling(20).mean();sd=c.rolling(20).std(ddof=0)
    lower=cross(c-(avg-2*sd),c);upper=cross(c-(avg+2*sd),c)
    dif=c.ewm(span=12,adjust=False).mean()-c.ewm(span=26,adjust=False).mean()
    high=f.high.rolling(9,min_periods=1).max()
    low=f.low.rolling(9,min_periods=1).min()
    rsv=((c-low)*100/(high-low)).fillna(50.)
    k=pd.concat([pd.Series([50.]),rsv.reset_index(drop=True)],ignore_index=True).ewm(alpha=1/3,adjust=False).mean()
    d=k.ewm(alpha=1/3,adjust=False).mean()
    kd=pd.Series((k-d).iloc[1:].to_numpy(),index=f.index)
    out=pd.DataFrame(dict(long_ma=cross(c-c.rolling(60).mean(),c),
                          dual_ma=cross(c.rolling(5).mean()-avg,c),macd=cross(dif-dif.ewm(span=9,adjust=False).mean(),c),
                          short_ma=cross(c-c.rolling(10).mean(),c),kdj=cross(kd,100.)),index=f.index)
    out["boll"]=np.select([upper>0,lower<0],[-1,1],default=0)
    out["boll_trend"]=np.select([cross(c-avg,c)<0,upper>0],[-1,1],default=0)
    out["macd_no_stop"]=out.macd;out["boll_no_stop"]=out.boll
    return out.reindex(raw.index)


def reference(bars,signs,stop,fee,stress):
    cash,shares,entry,peak,dd=1.,0.,0.,1.,0.
    pending=0;force=False;buys=sells=wins=0;mark=0.;gap=0
    for i,(bar,signal) in enumerate(zip(bars,signs)):
        o,h,l,c,v,flag=bar
        valid=v>0 and np.isfinite(c)
        px=None
        if flag==2 and shares:
            px=0.
        elif i and valid:
            locked=stress and mark>0 and abs(h-l)<1e-9
            can_buy=not (locked and o>mark*1.047)
            can_sell=not (locked and o<mark*.953)
            if shares:
                stop_line=entry*(1-stop) if stop else -np.inf
                active=force or pending<0 or o<=stop_line
                if active and can_sell: px=o
                elif l<=stop_line:
                    if can_sell: px=stop_line
                    else: force=True
            elif pending>0 and can_buy and cash>0:
                shares=cash/(o*(1+fee));cash=0.;entry=o;buys+=1;pending=0
                force=bool(stop and l<=o*(1-stop))
        if px is not None:
            cash=shares*px*(1-fee);shares=0.;pending=0;force=False;sells+=1
            wins+=px*(1-fee)>entry*(1+fee)*(1+1e-12)
        if valid: mark=c;gap=0
        else:
            gap+=1
            if flag==2: mark=0.
        nav=cash+shares*(0. if stress and gap>=60 else mark)
        peak=max(peak,nav);dd=max(dd,1-nav/peak)
        if valid and signal:pending=signal
    return nav,dd,buys,sells,wins


def main():
    symbols,dates,panel=loadpan("all");rng=np.random.default_rng(2290)
    files=0;rows=0;maxerr=0.
    for period in ["screen_year","four_years"]:
        data=pd.read_csv(OUT/f"{period}_stocks.csv")
        sample=data[(data.rule=="long_ma")&(data["mode"]==3)]
        exceptional=sample[sample.blocked.gt(0)].symbol.head(3).tolist()+sample[sample.hold_nav.eq(0)].symbol.head(3).tolist()
        chosen=set(["002290.SZ","000001.SZ",*exceptional,*rng.choice(sample.symbol,9,replace=False)])
        for s in chosen:
            j=symbols.tolist().index(s)
            raw=pd.DataFrame({k:panel[k][j] for k in ["open","high","low","close","volume","flags"]},index=dates)
            sig=signals(raw);picked=data.loc[data.symbol==s];anchor=picked.anchor.iloc[0];end=PERIODS[period][1]
            bars=raw.loc[anchor:end].to_numpy()
            for r in picked.itertuples():
                sgn=sig.loc[anchor:end,r.rule].fillna(0).to_numpy()
                nav,dd,buys,sells,wins=reference(bars,sgn,STOPS[r.rule],[0,.001,.002,.001][r.mode],r.mode==3)
                assert (buys,sells,wins)==(r.buys,r.sells,r.wins),(s,r.rule,r.mode,(buys,sells,wins),(r.buys,r.sells,r.wins))
                err=max(abs(nav-r.nav),abs(dd-r.mdd));assert err<1e-9,(s,r.rule,err)
                maxerr=max(maxerr,err);rows+=1
            files+=1
    daily=pd.read_csv(OUT/"screen_year_example.csv");ma=daily[daily.rule=="long_ma"];rf,log,curve=audit_case(prices(),"next_open",10)
    np.testing.assert_allclose(ma.nav,[v for _,v in curve],rtol=1e-11)
    print(dict(instrument_windows=files,accounts_checked=rows,max_error=maxerr,example_daily_nav=len(ma)))
    (OUT/"validation.json").write_text(json.dumps(dict(instrument_windows=files,accounts_checked=rows,
        max_error=maxerr,example_daily_nav=len(ma)),indent=2),encoding="utf-8")


if __name__=="__main__":
    main()
