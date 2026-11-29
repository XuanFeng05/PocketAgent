"""Market-wide event is the unit of observation. Equal-year ordinary-date placebos use pre-signal conditions."""
import numpy as np
import pandas as pd
import warnings
from market_recovery import HERE,OUT,BASE,load,calendar_mask,signals

HORIZONS=(1,5,10,20,60)


def mark_paths(p,dates):
    n,t=p["close"].shape;valid=p["volume"]>0
    eligible=valid.copy()
    frames={}
    for j in range(n):eligible[j]&=np.cumsum(valid[j])>=100
    # Evaluate only regular forward horizons observable by the end of the archive.
    for h in HORIZONS:
        buf=np.full((n,t),np.nan,np.float32)
        for j in range(n):
            op=p["open"][j];c=p["close"][j];ok=valid[j];cut=p["flags"][j]==2
            mark=pd.Series(np.where(ok,c,np.where(cut,0.,np.nan))).ffill().to_numpy()
            start=np.arange(t-h-1);entry=start+1;finish=entry+h
            active=eligible[j,start]
            if not active.any():continue
            start=start[active];entry=entry[active];finish=finish[active]
            bought=valid[j,entry];buf[j,start]=0.
            ix=start[bought];ex=finish[bought];en=entry[bought]
            value=np.where(ok[ex],op[ex]*.999,mark[ex])/(op[en]*1.001)-1
            buf[j,ix]=value
        with warnings.catch_warnings():
            warnings.simplefilter("ignore",RuntimeWarning)
            result=np.concatenate([np.nanmedian(buf[:,a:a+64],axis=0) for a in range(0,t,64)])
        frames["f"+str(h)]=result
        del buf
    d=pd.DataFrame(frames,index=dates)
    d["n"]=eligible.sum(axis=0)
    return d


def main():
    _,dates,p=load(BASE/"lifetime");g=pd.read_parquet(OUT/"daily.parquet")
    original=pd.read_csv(BASE/"lifetime/market.txt",sep=" ")
    wash=set(pd.to_datetime(original.loc[original.wash==1,"date"]))
    d=mark_paths(p,dates);d.to_parquet(OUT/"date_returns.parquet")
    s=signals(g);normal=calendar_mask(dates)
    breadth=pd.read_csv(BASE/"lifetime/market.txt",sep=" ").breadth.shift().to_numpy()
    recent=g.ew_index.pct_change(5).shift().to_numpy()
    rng=np.random.default_rng(37403);records=[];matched=[]
    for key in s:
        ix=np.flatnonzero(s[key].to_numpy()&(dates.year>=1997))
        excluded=np.zeros(len(dates),bool)
        for i in ix:excluded[max(0,i-10):i+11]=True
        for h in HORIZONS:
            f=d["f"+str(h)].to_numpy()
            actual=[];null=[];years=[]
            for i in ix:
                if not np.isfinite(f[i]) or not np.isfinite(recent[i]):continue
                pool=np.flatnonzero(normal&~excluded&(dates.year==dates[i].year)&np.isfinite(f)&np.isfinite(recent)&(d.n>=100))
                if len(pool)<6:continue
                distance=np.abs(breadth[pool]-breadth[i])/.10+np.abs(recent[pool]-recent[i])/.025
                pool=pool[np.argsort(distance,kind="stable")[:min(16,len(pool))]]
                actual.append(f[i]);null.append(rng.choice(f[pool],2000));years.append(dates[i].year)
                if h==10:records.append(dict(rule=key,signal=str(dates[i].date()),n=int(d.n.iloc[i]),median_10=f[i],
                                            matched_median=np.median(f[pool]),pool=len(pool),same_day_wash=int(pd.Timestamp(dates[i]) in wash)))
            if not actual:continue
            null=np.stack(null);years=np.array(years);actual=np.array(actual)
            for label,begin,end in [("past",1997,2025),("old",2004,2013),("early",2014,2021),("main",2022,2025),("extension",2026,2026)]:
                yn=np.unique(years[(years>=begin)&(years<=end)])
                if not len(yn):continue
                obs=np.array([actual[years==y].mean() for y in yn]);controls=np.stack([null[years==y].mean(axis=0) for y in yn]).mean(axis=0)
                matched.append(dict(period=label,rule=key,horizon=h,events=int(np.isin(years,yn).sum()),years=len(yn),
                        positive_years=int((obs>0).sum()),actual=obs.mean(),after_removing_best_year=np.delete(obs,np.argmax(obs)).mean() if len(obs)>1 else None,
                        placebo_median=np.median(controls),placebo05=np.quantile(controls,.05),placebo95=np.quantile(controls,.95)))
    pd.DataFrame(records).to_csv(HERE/"market_events.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(matched).to_csv(HERE/"placebo.csv",index=False,encoding="utf-8-sig")


if __name__=="__main__":
    main()
