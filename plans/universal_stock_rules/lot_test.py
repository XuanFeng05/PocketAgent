"""Separate RMB trade ledger for the focal two-clock rule. Trading each stock is subject to its own cash."""
import numpy as np
import pandas as pd
from market import OUT,HERE,J,loadpan,dump
from old_data import HIST,load
from pairs import CASES
from data import DATA
from run import describe


def source(old):
    folder=OUT/"reserved" if old=="reserved" else HIST if old=="old" else OUT
    names,ds,p=load(folder) if old!="recent" else loadpan("all")
    if old=="recent":raw=np.load(J/"indicator_selection/raw_open.npy",mmap_mode="r")
    else:
        manifest=pd.read_csv(J/"universe.csv").set_index("symbol")
        raw=np.full(p["close"].shape,np.nan,dtype=np.float32)
        for i,s in enumerate(names):
            f=pd.read_parquet(DATA/manifest.at[s,"source"],columns=["datetime","open"]).set_index("datetime")
            raw[i]=f.open.reindex(ds).to_numpy()
    w=pd.read_csv(folder/"market.txt",sep=" ").wash.to_numpy();h=pd.read_csv(folder/"pair_days.txt",sep=" ").ten.to_numpy()
    warm=np.full(len(names),len(ds))
    for j in range(len(names)):
        obs=np.flatnonzero(p["volume"][j]>0)
        if len(obs)>=100:warm[j]=obs[99]
    return names,ds,p,raw,h,w,warm


def simulate(inputs,start,end,real,capital,multiple=0,investable=1.):
    sy,ds,p,raw,ho,wash,warm=inputs
    n=len(sy);market_first=ds.searchsorted(pd.Timestamp(start));last=ds.searchsorted(pd.Timestamp(end),side="right")
    reserve=capital*(1-investable)
    cash=np.full((2,n),capital*investable/2);units=np.zeros_like(cash);entry=np.zeros_like(cash);peak=np.full(n,capital,dtype=float);dd=np.zeros(n)
    buys=np.zeros_like(cash,int);forced=np.zeros_like(cash,bool);age=np.zeros(n,int);seen=np.zeros(n,bool)
    prior=np.zeros(n);days_missing=np.full(n,9999);blocked=np.zeros(n,int);exposure=np.zeros(n,int);part=np.zeros(n,float)
    minlots=np.where(np.char.startswith(sy.astype(str),"688"),2,1)
    leg_peak=np.full((2,n),capital*investable/2.)
    for i in range(market_first,last):
        valid=p["volume"][:,i]>0;o=p["open"][:,i];hi=p["high"][:,i];lo=p["low"][:,i];flag=p["flags"][:,i]==2
        flat=valid&(abs(hi-lo)<1e-9)&(prior>0);up=real&flat&(o>prior*1.047);dn=real&flat&(o<prior*.953)
        for k in range(2):
            had=units[k]>0;hard=entry[k]*.92;take=entry[k]*1.06;outprice=np.full(n,np.nan)
            if k==0:forced[k]|=had&(ho[i]==-1)
            else:forced[k]|=had&valid&(o<=hard)
            sell_open=had&valid&(forced[k]|((k==1)&(o>=take)))
            blocked+=sell_open&dn
            outprice[sell_open&~dn]=o[sell_open&~dn]
            if k==1:
                stop=had&valid&~sell_open&(lo<=hard);profit=had&valid&~sell_open&~stop&(hi>=take)
                outprice[stop&~dn]=hard[stop&~dn];outprice[profit&~dn]=take[profit&~dn]
                forced[k]|=stop&dn
            outprice[had&flag]=0
            sold=np.isfinite(outprice)
            if sold.any():
                value=units[k,sold]*outprice[sold];fee=np.minimum(value,np.maximum(5. if real else 0.,value*.001))
                cash[k,sold]+=value-fee;units[k,sold]=0;forced[k,sold]=False
            potential=~had&valid&seen&(cash[k]>1e-10)
            order=potential&((ho[i]==1) if k==0 else ((wash[i-1]==1)&(p["volume"][:,i-1]>0)))
            blocked+=order&up
            idx=np.flatnonzero(order&~up)
            if len(idx):
                budget=cash[k,idx]
                if multiple:budget=np.minimum(budget,multiple*np.maximum(0,budget-.85*leg_peak[k,idx]))
                available=budget>1e-8
                idx=idx[available];budget=budget[available];value=budget/1.001
                if real:
                    lot=100*raw[idx,i]
                    assert np.isfinite(lot).all() and (lot>0).all()
                    sizes=np.floor(value/lot).astype(int)
                    sizes-=(sizes*lot+np.maximum(5.,sizes*lot*.001)>budget+1e-8)
                    ok=sizes>=minlots[idx];blocked[idx[~ok]]+=1;idx=idx[ok];value=sizes[ok]*lot[ok]
                fee=np.maximum(5. if real else 0.,value*.001)
                units[k,idx]=value/o[idx];cash[k,idx]-=value+fee;entry[k,idx]=o[idx];buys[k,idx]+=1
                if k==1:age[idx]=0;forced[k,idx]|=lo[idx]<=o[idx]*.92
            if k==1:
                age+=valid&(units[k]>0);forced[k]|=(units[k]>0)&(age>=10)
        days_missing=np.where(valid,0,days_missing+1);prior=np.where(valid,p["close"][:,i],np.where(flag,0.,prior))
        marked=np.where(real&(days_missing>=60),0.,prior)
        leg_peak=np.maximum(leg_peak,cash+units*marked)
        invested=units.sum(axis=0)*marked;nav=reserve+cash.sum(axis=0)+invested
        assert np.min(cash)>-1e-6
        peak=np.maximum(peak,nav);dd=np.maximum(dd,1-nav/peak);seen|=valid&(warm<=i)
        exposure+=np.any(units>0,axis=0);part+=np.divide(invested,nav,out=np.zeros(n),where=nav>0)
    return pd.DataFrame(dict(symbol=sy,start_ready=(p["volume"][:,market_first]>0)&(warm<=market_first),nav=nav/capital,
                 mdd=dd,buys=buys.sum(axis=0),blocked=blocked,days_in=exposure,mean_stock_weight=part/(last-market_first)))


def main():
    rows=[];diff=[]
    for name,labels in [("reserved",["reserved"]),("old",["old"]),("recent",["early","main","extension","continuous","screen"])]:
        source_data=source(name)
        for tag in labels:
            a,b,y=CASES.get(tag,("1997","2003-12-31",7))
            expected=pd.read_parquet(OUT/f"pair_{tag}.parquet").query("mode==0 and rule=='pair_post10'").set_index("symbol")
            for real,capital in [(False,100000),(True,100000),(True,20000)]:
                s=simulate(source_data,a,b,real,capital).set_index("symbol")
                if not real:
                    err=max(abs(s.nav-expected.nav).max(),abs(s.mdd-expected.mdd).max());assert err<1e-9,(tag,err);diff.append(err)
                q=s[s.start_ready];rows.append(dict(period=tag,capital=capital,realistic=real,n=len(q),positive=q.nav.gt(1+1e-10).sum(),
                  negative=q.nav.lt(1-1e-10).sum(),never=q.buys.eq(0).sum(),positive_rate=q.nav.gt(1+1e-10).mean(),median=q.nav.median()-1,
                  median_cagr=q.nav.median()**(1/y)-1 if y else None,median_mdd=q.mdd.median(),q10=q.nav.quantile(.1)-1,worst=q.nav.min()-1,
                  mean_exposure=q.mean_stock_weight.mean(),blocked=int(q.blocked.sum()),dd15_positives=int((q.nav.gt(1+1e-10)&q.mdd.le(.15)).sum())))
    pd.DataFrame(rows).to_csv(HERE/"lot_stress.csv",index=False,encoding="utf-8-sig")
    print("independent per-stock holdings maximum error",max(diff))
    print(pd.DataFrame(rows).query("period=='main'").round(4).to_string(index=False))


if __name__=="__main__":main()
