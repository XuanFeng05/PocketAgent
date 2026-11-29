"""Independent timestamp- and cent-based checks on real local quotes."""
import numpy as np
import pandas as pd
from shocks import HERE,OUT,BASE,PREVIOUS,J,load,dump
from data import DATA
from minutes import SLOTS


def main():
    sy,ds,p=load(BASE/"lifetime")
    bits=np.load(OUT/"bits.npy",mmap_mode="r");ib=np.load(OUT/"intraday_bits.npy",mmap_mode="r");ab=np.load(OUT/"anchor_bits.npy",mmap_mode="r")
    raw=np.memmap(PREVIOUS/"raw_lifetime.bin",mode="r",dtype="<f8",shape=(len(ds),len(sy)))
    market=pd.read_csv(BASE/"lifetime/market.txt",sep=" ").ew_return.to_numpy()
    u=pd.read_csv(J/"universe.csv").set_index("symbol")
    rng=np.random.default_rng(4811);tests=0;intraday=0;anchors=0
    for name in ["002290.SZ","000001.SZ","600036.SH","300750.SZ","688599.SH","600837.SH","600695.SH"]:
        j=list(sy).index(name);good=p["volume"][j]>0;dates=np.flatnonzero(good)
        c=p["close"][j];high=p["high"][j];low=p["low"][j];volume=p["volume"][j]
        source=pd.read_parquet(DATA/u.at[name,"source"]).set_index("datetime").reindex(ds)
        # Include many actual signals for boundary checks in addition to ordinary dates.
        tested=np.unique(np.r_[rng.choice(dates,min(100,len(dates)),replace=False),np.flatnonzero(bits[j]&255)[::3],
                              np.flatnonzero(ib[j])[::3]])
        for t in tested:
            previous=dates[dates<t];word=iw=0;md=ds[t].strftime("%m-%d")
            eligible=len(previous)>=100 and good[t] and previous[-1]==t-1 and not("01-15"<=md<="03-15" or "09-20"<=md<="10-20")
            if eligible:
                ix=previous[-20:];pc=c[t-1];gain=c[t]/pc-1;med=np.median(volume[ix])
                flat=abs(high[t]-low[t])<1e-10*max(1,high[t]);above=gain>=.07-1e-10
                top=above and not flat and c[t]>=high[t]-.1*(high[t]-low[t])-1e-11
                vol=top and volume[t]>=1.5*med
                regime=120 if name.startswith("688") or (name.startswith("30") and ds[t]>=pd.Timestamp("2020-08-24")) else 110
                rp=round(source.close.iloc[t-1]*100);rc=round(source.close.iloc[t]*100)
                adj=raw[t,j]/p["open"][j,t];prev_adj=raw[t-1,j]/p["open"][j,t-1]
                steady=np.isclose(adj,prev_adj,atol=1e-7,rtol=1e-6)
                cap=rc==(rp*regime+50)//100 and steady and ds[t]>=pd.Timestamp("1996-12-16")
                flags=[vol,top,top and volume[t]<=med,high[t]/pc>=1.07-1e-10 and not flat and c[t]<=.5*(high[t]+low[t]) and c[t]<=.97*high[t],
                       vol and c[t]>max(high[previous[-60:]])*(1+1e-10),vol and gain-market[t]>=.05-1e-10,cap and not flat,above and flat]
                word=sum(1<<k for k,f in enumerate(flags) if f)
                if steady:
                    recent=previous[-41:];tr=np.maximum(high[recent[1:]]-low[recent[1:]],np.maximum(abs(high[recent[1:]]-c[recent[:-1]]),abs(low[recent[1:]]-c[recent[:-1]])))/c[recent[1:]]
                    near=pc>=.95*max(high[previous[-60:]]) and pc>np.mean(c[previous[-60:]])
                    tight=tr[-10:].mean()<=.75*tr.mean() and np.mean(volume[previous[-10:]])<=.8*np.mean(volume[previous[-40:]])
                    for k,(pct,condition) in enumerate([(105,True),(105,near),(105,tight),(105,pc<=.8*max(high[previous[-60:]])),(103,near),(107,near)]):
                        level=(rp*pct+99)//100
                        if condition and round(source.open.iloc[t]*100)<level<=round(source.high.iloc[t]*100):iw|=1<<k
            assert word==int(bits[j,t])&255,(name,ds[t],word,int(bits[j,t])&255)
            assert iw==ib[j,t],(name,ds[t],iw,ib[j,t])
            tests+=1;intraday+=1
        events=np.flatnonzero(bits[j]&1)
        for i in rng.choice(len(events),min(25,len(events)),replace=False):
            a=events[i];b=min(a+21,events[i+1] if i+1<len(events) else len(ds));seen=set()
            if b<=a+1:continue
            frame=source.iloc[a:b];qp=frame.open.to_numpy()/p["open"][j,a:b]
            ap=frame.amount.to_numpy()/frame.volume.to_numpy()/qp;value=frame.amount.to_numpy()
            valid=(good[a:b]&(value>0)&(frame.amount/frame.volume>=frame.low-.015).to_numpy()&(frame.amount/frame.volume<=frame.high+.015).to_numpy())
            if not valid[0]:continue
            under=False
            for t in range(a+1,b):
                k=t-a;md=ds[t].strftime("%m-%d")
                if not valid[k] or "01-15"<=md<="03-15" or "09-20"<=md<="10-20":break
                avg=np.sum(value[:k])/np.sum(value[:k]/ap[:k])
                touch=low[t]<=avg*(1+1e-10);hold=c[t]>=avg*(1-1e-10);fix=low[t]<=ap[0]*(1+1e-10) and c[t]>=ap[0]*(1-1e-10)
                thin=volume[t]<=.5*volume[a]
                cond=(fix,touch and hold,touch and hold and thin,touch and hold and c[t]/c[t-1]>1+market[t],
                      under and hold,touch and not hold,t==a+5,fix and thin)
                flags=[z for z,result in enumerate(cond) if result and z not in seen and k>=2]
                word=sum(1<<z for z in flags);seen.update(flags);under|=not hold
                assert ab[j,t]==word,(name,ds[t],ab[j,t],word);anchors+=1
    # Verify the same-day control populations for every stored date.
    for t in range(0,len(ds),80):
        x=bits[:,t:t+80];real=np.count_nonzero(x&1,axis=0)
        for i in range(8):np.testing.assert_array_equal(real,np.count_nonzero(x&(1<<(8+i)),axis=0))
    minute=pd.read_parquet(OUT/"minute_observations.parquet")
    samples=minute.sample(100,random_state=5568);cache={};num=0
    for e in samples.itertuples():
        if e.symbol not in cache:
            f=DATA/u.at[e.symbol,"source"]
            q=pd.read_parquet(f.parent/"5min_none.parquet").set_index("datetime").sort_index()
            orig=pd.read_parquet(f).set_index("datetime").sort_index()
            cache[e.symbol]=(q,orig)
        q,orig=cache[e.symbol];z=q.loc[str(e.date.date())];assert len(z)==48
        previous=orig.loc[:e.date].close.iloc[-2]
        rate=120 if e.symbol.startswith("688") or (e.symbol.startswith("30") and e.date>=pd.Timestamp("2020-08-24")) else 110
        rc=round(previous*100)
        if e.rule in ("near5","any5","tight5"):cap=int(np.floor(((rc*105+99)//100)*1.01+1e-8))/100
        else:cap=int(np.floor(z.close.iloc[e.trigger_slot]*100*1.005+1e-8))/100
        cap=min(cap,((rc*rate+50)//100-1)/100)
        fill=False;day=False
        for k in range(e.trigger_slot+1,48):
            bar=z.iloc[k];blocked=bar.volume<=0 or (abs(bar.high-bar.low)<1e-9 and bar.open>1.047*previous)
            if blocked:continue
            if k==e.trigger_slot+1:fill=bar.open<=cap+1e-9
            if bar.open<=cap+1e-9 or bar.low<cap-1e-7:day=True;break
        assert (fill,day)==(e.next_bar_fill,e.day_fill),(e.symbol,e.date,e.rule)
        num+=1
    dump(HERE/"feature_checks.json",dict(close_signal_words=tests,intraday_words=intraday,anchor_words=anchors,
                   matched_days=len(ds),minute_orders=num));print(tests,intraday,anchors,num)


if __name__=="__main__":main()
