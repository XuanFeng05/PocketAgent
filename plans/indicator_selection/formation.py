"""Quarterly frozen candidate lists and subsequent single-stock results."""
import hashlib
import numpy as np
import pandas as pd

from data import HERE,J,OUT,RULES,calendar,loadpan

SELECTORS=("efficiency","low_vol","past_rule")
RANDOM=tuple(f"random_{i}" for i in range(1,11))


def neutral_order(symbols,seed):
    keys=[hashlib.sha256(f"{seed}|{s}".encode()).digest() for s in symbols]
    return np.argsort(np.argsort(keys,kind="stable"),kind="stable")


def score_snapshot(t,eligible,pan,amount):
    close=pan["close"][eligible,t-63:t+1]
    delta=np.diff(close,axis=1)
    path=np.abs(delta).sum(axis=1)
    efficiency=np.divide(close[:,-1]-close[:,0],path,out=np.zeros_like(path),where=path>0)
    vol=(delta/close[:,:-1]).std(axis=1,ddof=1)
    liquidity=np.median(amount[eligible,t-19:t+1],axis=1)
    return efficiency,-vol,liquidity


def form(tape="full",suffix=""):
    names,dates,pan=loadpan("all")
    amount=np.load(OUT/"amount.npy",mmap_mode="r")
    actual=calendar(dates);ends=np.flatnonzero(actual | (dates==dates[-1]))
    shape=(len(ends),len(names),len(RULES))
    cum=np.memmap(OUT/f"{tape}_cum.bin",dtype="<f8",mode="r",shape=shape)
    qr=np.memmap(OUT/f"{tape}_quarter.bin",dtype="<f8",mode="r",shape=shape)
    tie=neutral_order(names,1)
    observed=np.zeros(len(names),dtype=int);history_obs=[];previous=-1
    features=[];returns=[]
    for k,t in enumerate(ends):
        observed+=(pan["volume"][:,previous+1:t+1]>0).sum(axis=1)
        previous=t;history_obs.append(observed.copy())
        if not actual[t] or t<252 or k<4 or dates[t]<pd.Timestamp("2013-12-01"):continue
        have=(pan["volume"][:,t-252:t+1]>0).all(axis=1) & (history_obs[k-4]>=100)
        have &= np.isfinite(amount[:,t-19:t+1]).all(axis=1) & (amount[:,t-19:t+1]>0).all(axis=1)
        have &= (cum[k-4]>0).all(axis=1)
        idx=np.flatnonzero(have)
        eff,low,liq=score_snapshot(t,idx,pan,amount)
        keep=np.lexsort((tie[idx],-liq))[:(len(idx)+1)//2]
        ids=idx[keep]
        scores=pd.DataFrame(dict(t=t,day=str(dates[t].date()),j=ids,symbol=names[ids],
                      efficiency=eff[keep],low_vol=low[keep],median_amount=liq[keep]))
        for r,name in enumerate(RULES):
            scores["past_"+name]=cum[k,ids,r]/cum[k-4,ids,r]-1
        features.append(scores)
        if k+1>=len(ends):continue
        finish=ends[k+1];marked=np.array(pan["close"][ids,t],copy=True)
        for d in range(t+1,finish+1):
            ok=pan["volume"][ids,d]>0
            marked[ok]=pan["close"][ids[ok],d]
            marked[pan["flags"][ids,d]==2]=0.
        realized=pd.DataFrame(dict(t=t,j=ids,finish=str(dates[finish].date()),full_quarter=bool(actual[finish]),
                                   hold=marked/pan["close"][ids,t]/1.001-1))
        for r,name in enumerate(RULES):realized[name]=qr[k+1,ids,r]-1
        returns.append(realized)
    pd.concat(features,ignore_index=True).to_parquet(OUT/f"features{suffix}.parquet",index=False)
    pd.concat(returns,ignore_index=True).to_parquet(OUT/f"next_quarter{suffix}.parquet",index=False)


def schedules(names,suffix=""):
    features=pd.read_parquet(OUT/f"features{suffix}.parquet")
    ordering={name:neutral_order(names,i) for i,name in enumerate(RANDOM,1)}
    tie=ordering[RANDOM[0]]
    result={}
    for t,g in features.groupby("t",sort=True):
        ids=g.j.to_numpy()
        rand={name:ids[np.argsort(key[ids])][:20] for name,key in ordering.items()}
        pool=ids[np.argsort(tie[ids])]
        by_rule={}
        for r,rule in enumerate(RULES):
            choices={"pool":pool,**rand}
            for s in SELECTORS:
                metric=g["past_"+rule if s=="past_rule" else s].to_numpy()
                choices[s]=ids[np.lexsort((tie[ids],-metric))[:20]]
            by_rule[r]=choices
        result[int(t)]=by_rule
    return result


if __name__=="__main__":form()
