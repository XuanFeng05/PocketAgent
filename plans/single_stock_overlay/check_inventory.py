"""Independent stock ledger, plus the first five-minute bars that genuinely penetrate the orders."""
import numpy as np
import pandas as pd
from study import HERE,OUT,BASE,J,loadpan,dump,PERIODS
from old_data import load,HIST
import sys
import subprocess
sys.path.insert(0,str(HERE.parent/"stock_indicator_replay"))
from ma60_audit import minute_groups,prices


def features(frame):
    d=frame[frame.volume.gt(0)].copy()
    prev=d.close.shift()
    tr=np.maximum(d.high-d.low,np.maximum(abs(d.high-prev),abs(d.low-prev)));tr.iloc[0]=d.high.iloc[0]-d.low.iloc[0]
    d["atr"]=tr.rolling(14).mean()
    d["ema"]=d.close.ewm(span=20,adjust=False).mean()
    d["eff"]=d.close.diff(60).abs()/d.close.diff().abs().rolling(60).sum()
    d["count"]=np.arange(len(d))+1
    return d[["close","atr","ema","eff","count"]].reindex(frame.index).ffill().shift()


def replay(frame,ref,dates,rule,mode,minutes=None):
    cash,q,peak,mdd=1.,0.,1.,0.
    buys=sells=both=0;started=anchored=False;age=99999;mark=0.;details=[]
    rate=.002 if mode==1 else .001
    for ix in dates:
        date=frame.index[ix];o,h,l,c,v,flag=frame.iloc[ix]
        prev,atr,ema,eff,count=ref.iloc[ix]
        valid=v>0;age=0 if valid else age+1
        if flag==2:q=0.;mark=0.
        oldnav=cash+q*mark
        if mode==2 and age==60:oldnav=cash+q*mark
        lock=mode==2 and valid and h==l and prev>0
        if anchored and valid:
            if not started:
                weight=0 if rule=="start_cash" else .25
                if not (lock and o>1.047*prev) or weight==0:
                    spend=cash*weight;q=spend/(o*(1+rate));cash-=spend;started=True;buys+=int(spend>0)
            else:
                if mode==2 and date!=frame.index[0] and (frame.volume.iloc[max(0,ix-60):ix].fillna(0)<=0).all():oldnav=cash
                band=.5 if rule=="atr_half" else 1.
                center=ema if rule=="ema_center" else prev
                bid=center-band*atr;ask=center+band*atr
                bq=min(.1*oldnav,cash/(1+rate),max(0.,.5*oldnav-q*prev))/bid if bid>0 else 0.
                sq=min(q,.1*oldnav/ask)
                pad=.25*atr if mode==3 else 0.
                tol=1e-10*max(1.,prev)
                allowed=(bq>1e-12 and bid<prev-tol and (rule!="range_only" or eff<=.25+1e-12) and not(lock and o>prev*1.047))
                can_sell=sq>1e-12 and ask>prev+tol and not(lock and o<prev*.953)
                buy=allowed and l<bid-pad-tol;sell=can_sell and h>ask+pad+tol
                if minutes is not None and date in minutes:
                    bars=minutes[date]
                    tb=np.flatnonzero(bars[:,2]<bid-pad-tol) if allowed else []
                    ts=np.flatnonzero(bars[:,1]>ask+pad+tol) if can_sell else []
                    assert buy==bool(len(tb)) and sell==bool(len(ts))
                    details.append((date,buy,sell,int(tb[0]) if len(tb) else -1,int(ts[0]) if len(ts) else -1))
                bp=min(o,bid);sp=max(o,ask)
                if buy and sell:
                    both+=1
                    if mode==4:
                        if bq*(c-bp*(1+rate))<=sq*(sp*(1-rate)-c):sell=False
                        else:buy=False
                if sell:cash+=sq*sp*(1-rate);q-=sq;sells+=1
                if buy:cash-=bq*bp*(1+rate);q+=bq;buys+=1
                if q<1e-14:q=0.
        if valid:
            anchored|=(count>=99)
            mark=c
        val=cash+q*(0 if mode==2 and age>=60 else mark)
        peak=max(peak,val);mdd=max(mdd,1-val/peak)
    return (val,mdd,buys,sells,both),details


def main():
    sy,ds,p=loadpan("all");lookup={s:j for j,s in enumerate(sy)}
    from study import R
    audit_file=OUT/"inventory_through_2026.csv"
    subprocess.run([str(R/"runtime_layer/tmp/inventory_rule.exe"),str(J/"all"),str(J/"all/bars.bin"),str(BASE/"market.txt"),
                  str(BASE/"pair_days.txt"),"2022-01-01","2026-11-27",str(audit_file)],check=True)
    orig=pd.read_csv(audit_file,low_memory=False);minutes=minute_groups(prices())
    candidates=["002290.SZ","688599.SH","000001.SZ","600036.SH","600734.SH","000697.SZ"]
    tests=0;maximum=0.;trace=[]
    for symbol in candidates:
        j=lookup[symbol]
        f=pd.DataFrame({k:p[k][j] for k in ["open","high","low","close","volume","flags"]},index=ds)
        ref=features(f);idx=np.flatnonzero((ds>="2022")&(ds<="2026-11-27"))
        for rule,mode in [("atr1",0),("atr1",1),("start_cash",0),("atr_half",3),("ema_center",4),("range_only",0)]:
            result,lines=replay(f,ref,idx,rule,mode,minutes if symbol=="002290.SZ" and rule=="atr1" and mode==0 else None)
            actual=orig[(orig.symbol==symbol)&(orig.rule==rule)&(orig["mode"]==mode)].iloc[0]
            err=max(abs(result[0]-actual.nav),abs(result[1]-actual.mdd))
            assert err<1e-8 and tuple(result[2:])==(actual.buys,actual.sells,actual.both),(symbol,rule,mode,result,actual.to_dict())
            maximum=max(maximum,err);tests+=1;trace+=lines
    d=pd.DataFrame(trace,columns=["date","buy","sell","buy_bar","sell_bar"])
    d.to_csv(OUT/"minute_check.csv",index=False);assert len(d)==242
    dump(HERE/"grid_checks.json",dict(independent_accounts=tests,max_error=maximum,minute_days=len(d),bars=48*len(d),
            buy_days=int(d.buy.sum()),sell_days=int(d.sell.sum()),both=int((d.buy&d.sell).sum())))
    print("checked",tests,"accounts and",len(d),"actual 5-minute sessions")


if __name__=="__main__":main()
