"""Construct quarterly peers from trailing data, then evaluate close-only peer conditions."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS","3")
from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"ordinary_pullbacks"))
from research import R,J,BASE,PREVIOUS,PERIODS,sources,summarize,dump,sha
from old_data import load

OUT=BASE/"peer_confirmation"
OUT.mkdir(exist_ok=True)
NAMES=("lag","sync","lag_turn","lag_strong","sync_high","medium_lag","medium_sync",
       "random_lag","random_sync","random_medium_lag","random_medium_sync","fade")
RNG_SEED=187319


def features(p,market):
    n,t=p["close"].shape
    daily=np.full((n,t),np.nan,np.float32)
    five=np.full_like(daily,np.nan);twenty=np.full_like(daily,np.nan)
    flags=np.zeros((n,t),np.uint8)
    for j in range(n):
        ix=np.flatnonzero(p["volume"][j]>0)
        if len(ix)<2:continue
        c=p["close"][j,ix];h=pd.Series(p["high"][j,ix]);s=pd.Series(c)
        assert np.isfinite(c).all() and c.min()>0
        consecutive=np.diff(ix)==1
        raw=np.diff(np.log(c))
        dd=np.full(t,np.nan);eligible=ix[1:][consecutive]
        dd[eligible]=raw[consecutive]-np.log1p(market[eligible])
        daily[j]=dd
        cumulative=np.r_[0.,np.cumsum(np.nan_to_num(dd))]
        counts=np.r_[0,np.cumsum(np.isfinite(dd))]
        for k,dest in ((5,five),(20,twenty)):
            valid=counts[k:]-counts[:-k]==k
            dest[j,k-1:]=np.where(valid,np.expm1(cumulative[k:]-cumulative[:-k]),np.nan)
        flag=(s>h.rolling(20).max().shift()).astype(np.uint8).to_numpy()
        flag|=(s>=.90*h.rolling(60).max()).astype(np.uint8).to_numpy()<<1
        flag|=(s<s.rolling(10).mean()).astype(np.uint8).to_numpy()<<2
        flag[1:]|=((raw>0)&(dd[ix[1:]]>0)&consecutive).astype(np.uint8)<<3
        flags[j,ix]=flag
    return daily,five,twenty,flags


def match(daily,cut,quarter,names):
    ids=np.array([],int)
    peers=np.full((len(names),8),-1,dtype=np.int32)
    placebo=peers.copy()
    quality=np.full(peers.shape,np.nan,np.float32)
    if cut<126:return peers,placebo,quality,ids
    formation=daily[:,cut-126:cut]
    counts=np.isfinite(formation).sum(axis=1)
    ids=np.flatnonzero((counts>=110)&np.isfinite(formation[:,-1]))
    if len(ids)<20:return peers,placebo,quality,ids
    x=formation[ids].astype(float);x-=np.nanmean(x,axis=1)[:,None]
    x=np.nan_to_num(x);norm=np.sqrt((x*x).sum(axis=1))
    ids=ids[norm>1e-12];x=np.ascontiguousarray(x[norm>1e-12]/norm[norm>1e-12,None])
    if len(ids)<20:return peers,placebo,quality,ids
    for start in range(0,len(ids),256):
        group=np.arange(start,min(start+256,len(ids)));scores=x[group]@x.T
        scores[np.arange(len(group)),group]=-np.inf
        top=np.argpartition(-scores,7,axis=1)[:,:8]
        for row,a in enumerate(group):
            rank=top[row]
            threshold=scores[row,rank].min()
            if np.sum(scores[row]==threshold)>np.sum(scores[row,rank]==threshold):
                better=np.flatnonzero(scores[row]>threshold);tied=np.flatnonzero(scores[row]==threshold)
                rank=np.r_[better,tied[:8-len(better)]]
            rank=rank[np.lexsort((ids[rank],-scores[row,rank]))]
            rank=rank[scores[row,rank]>=.30]
            k=len(rank)
            if k==0:continue
            j=ids[a];peers[j,:k]=ids[rank];quality[j,:k]=scores[row,rank]
            avoid=set(rank);avoid.add(a);picked=[]
            rng=np.random.default_rng([RNG_SEED,int(names[j][:6]),quarter])
            while len(picked)<k:
                for b in rng.integers(len(ids),size=12):
                    if b not in avoid:
                        avoid.add(b);picked.append(b)
                        if len(picked)==k:break
            placebo[j,:k]=ids[picked]
    return peers,placebo,quality,ids


def group_returns(values,peers):
    g=values[peers]
    g=np.where(peers[:,:,None]>=0,g,np.nan)
    counts=np.isfinite(g).sum(axis=1)
    fraction=(g>0).sum(axis=1)/np.maximum(1,counts)
    g.sort(axis=1)
    left=np.maximum(0,(counts-1)//2)[:,None,:]
    right=(counts//2)[:,None,:]
    med=.5*(np.take_along_axis(g,left,axis=1)[:,0,:]+np.take_along_axis(g,right,axis=1)[:,0,:])
    med[counts<5]=np.nan
    return med,fraction


def signal_bits(five,twenty,own,peers,rnd,quality):
    tape=np.zeros(five.shape,np.uint16)
    enough=np.isfinite(quality).sum(axis=1)
    high_quality=np.nansum(quality,axis=1)/np.maximum(1,enough)>=.45
    for matrix,random in ((peers,False),(rnd,True)):
        m5,b5=group_returns(five,matrix);m20,b20=group_returns(twenty,matrix)
        strong=(m5>=.04)&(b5>=.7)
        medium=(m20>=.08)&(b20>=.7)
        lag=strong&(five>=-.04)&(five<=.01)
        sync=strong&(five>=.03)
        lag20=medium&(twenty>=-.08)&(twenty<=.02)
        sync20=medium&np.isfinite(twenty)&(five>0)&((own&2)>0)
        choices={7:lag,8:sync,9:lag20,10:sync20} if random else {
            0:lag,1:sync,2:lag&((own&8)>0),3:lag&high_quality[:,None],4:sync&((own&1)>0),
            5:lag20,6:sync20,11:(m5<=0)&((own&4)>0)}
        for bit,mask in choices.items():tape|=(mask.astype(np.uint16)<<bit)
    return tape


def main():
    sy,ds,p=load(BASE/"lifetime")
    market=pd.read_csv(BASE/"lifetime/market.txt",sep=" ")
    assert list(market.date)==list(ds.strftime("%Y-%m-%d"))
    daily,five,twenty,own=features(p,market.ew_return.to_numpy())
    shape=daily.shape
    tape=np.lib.format.open_memmap(OUT/"signals.npy",mode="w+",dtype="<u2",shape=shape)
    periods=ds.to_period("Q");starts=np.flatnonzero(np.r_[True,periods[1:]!=periods[:-1]])
    records=[];mapping={}
    for a,b in zip(starts,np.r_[starts[1:],len(ds)]):
        quarter=periods[a].ordinal
        peers,random,quality,eligible=match(daily,a,quarter,sy)
        mapping[str(quarter)+"p"]=peers;mapping[str(quarter)+"r"]=random;mapping[str(quarter)+"s"]=quality
        for left in range(a,b,16):
            right=min(b,left+16)
            tape[:,left:right]=signal_bits(five[:,left:right],twenty[:,left:right],own[:,left:right],peers,random,quality)
        count=(peers>=0).sum(axis=1)
        records.append(dict(quarter=str(periods[a]),first=str(ds[a].date()),eligible=len(eligible),
                            with5=int((count>=5).sum()),with8=int((count==8).sum()),
                            median_similarity=float(np.nanmedian(quality)) if np.isfinite(quality).any() else None))
        if a and ds[a].quarter==1 and ds[a].year%5==0:print(ds[a].year,flush=True)
    tape.flush()
    np.savez_compressed(OUT/"groups.npz",**mapping)
    pd.DataFrame(records).to_csv(HERE/"coverage.csv",index=False,encoding="utf-8-sig")
    for tag in ("main","old","reserved","lifetime"):
        folder,_,clock=sources(tag)
        symbols=(folder/"names.txt").read_text().split()
        dates=pd.DatetimeIndex(pd.to_datetime(pd.read_csv(PREVIOUS/f"before_{clock}.txt",sep=" ",usecols=["date"]).date))
        ix=pd.Index(sy).get_indexer(symbols);ts=ds.get_indexer(dates)
        assert min(ix.min(),ts.min())>=0
        with (OUT/f"signals_{clock}.bin").open("wb") as stream:
            for a in range(0,len(ts),64):
                np.ascontiguousarray(tape[np.ix_(ix,ts[a:a+64])].T,dtype="<u2").tofile(stream)
    print("Quarterly membership and all signal tapes built.", flush=True)


if __name__=="__main__":main()
