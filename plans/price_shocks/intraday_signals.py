import numpy as np
import pandas as pd

from shocks import HERE,OUT,BASE,PRIOR,PREVIOUS,load,sources,calendar_mask

RULE_BITS=("any5","near5","tight5","far5","near3","near7")


def fields(name,ds,p,j,raw):
    n=len(ds);result=np.zeros(n,dtype="<u4")
    ix=np.flatnonzero(p["volume"][j]>0)
    if len(ix)<101:return result
    c=p["close"][j,ix];o=p["open"][j,ix];hi=p["high"][j,ix];lo=p["low"][j,ix];v=p["volume"][j,ix]
    factor=raw[ix,j]/o;previous=np.r_[np.nan,c[:-1]];raw_previous=np.r_[0,np.rint(100*c[:-1]*factor[:-1])]
    true_range=np.maximum(hi-lo,np.maximum(abs(hi-previous),abs(lo-previous)))
    atr=pd.Series(true_range/c)
    vol=pd.Series(v)
    ma=pd.Series(c).rolling(60).mean().shift().to_numpy()
    top=pd.Series(hi).rolling(60).max().shift().to_numpy()
    prev10=atr.rolling(10).mean().shift().to_numpy();prev40=atr.rolling(40).mean().shift().to_numpy()
    near=(previous>=.95*top)&(previous>ma)
    tight=(prev10<=.75*prev40)&(vol.rolling(10).mean().shift().to_numpy()<=.8*vol.rolling(40).mean().shift().to_numpy())
    good=(np.arange(len(ix))>=100)&np.r_[False,np.diff(ix)==1]&calendar_mask(ds)[ix]
    good&=np.r_[False,np.isclose(factor[1:],factor[:-1],rtol=1e-6,atol=1e-7)]
    raw_high=np.rint(100*hi*factor);opening=np.rint(raw[ix,j]*100)
    for bit,(threshold,cond) in enumerate([(105,True),(105,near),(105,tight),(105,previous<=.8*top),(103,near),(107,near)]):
        trigger=np.ceil(raw_previous*threshold/100-1e-9)
        hit=good&cond&(opening<trigger)&(raw_high>=trigger)
        result[ix]|=hit.astype(np.uint32)<<bit
    return result


def main():
    names,ds,p=load(BASE/"lifetime");raw=np.memmap(PREVIOUS/"raw_lifetime.bin",mode="r",dtype="<f8",shape=(len(ds),len(names)))
    x=np.lib.format.open_memmap(OUT/"intraday_bits.npy",mode="w+",dtype="<u4",shape=(len(names),len(ds)))
    for j,name in enumerate(names):x[j]=fields(name,ds,p,j,raw)
    x.flush();rows=[]
    for y in sorted(set(ds.year)):
        a=x[:,ds.year==y]
        for bit,key in enumerate(RULE_BITS):rows.append(dict(year=y,rule=key,triggers=int(np.count_nonzero(a&(1<<bit)))))
    pd.DataFrame(rows).to_csv(HERE/"intraday_counts.csv",index=False,encoding="utf-8-sig")
    for stage in ("main","old","reserved","lifetime"):
        f,_,clock=sources(stage);ids=pd.Index(names).get_indexer((f/"names.txt").read_text().split())
        ix=ds.get_indexer(pd.to_datetime(pd.read_csv(OUT/f"calendar_{clock}.txt",sep=" ").date))
        with (OUT/f"intraday_{clock}.bin").open("wb") as stream:
            for i in range(0,len(ix),64):np.ascontiguousarray(x[np.ix_(ids,ix[i:i+64])].T,dtype="<u4").tofile(stream)
    print("Prior-range conditions and raw cent trigger tapes ready.")


if __name__=="__main__":main()
