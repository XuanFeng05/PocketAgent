"""Historical quantiles and the two previously verified incumbent size schedules."""
import numpy as np
import pandas as pd
from shocks import HERE,OUT,BASE,STAGED,load,sources

def main():
    names,ds,p=load(BASE/"lifetime")
    x=np.lib.format.open_memmap(OUT/"upper_quantile.npy",mode="w+",dtype="<u4",shape=(len(names),len(ds)))
    for j in range(len(names)):
        good=p["volume"][j]>0
        ids=np.flatnonzero(good&np.r_[False,good[:-1]])
        # Quantiles use only previously completed consecutive-date high/previous-close observations.
        rr=pd.Series(p["high"][j,ids]/p["close"][j,ids-1]-1,index=ids)
        values=[]
        for prob in (.95,.99):
            q=rr.rolling(120,min_periods=120).quantile(prob).reindex(range(len(ds))).ffill().shift()
            values.append(np.where(q.notna(),np.rint(q.clip(.02,.20)*10000),0).astype(np.uint32))
        x[j]=values[0]|(values[1]<<16)
    x.flush()
    ln=(STAGED/"spring_names.txt").read_text().split()
    for tag in ("main","old","reserved","lifetime"):
        folder,m,clock=sources(tag);sy=(folder/"names.txt").read_text().split()
        day=pd.read_csv(OUT/f"calendar_{clock}.txt",sep=" ");flags=pd.read_csv(STAGED/f"history_{clock}.txt",sep=" ")
        assert flags.date.equals(day.date)
        pos=[(i,k) for i,b in enumerate(flags["flags"]) for k in range(5) if b&(1<<k)]
        prev=np.fromfile(STAGED/f"spring_{clock}.bin",dtype="<u2").reshape(len(pos),len(ln))
        rec=day.allocation.to_numpy().copy();pan=np.full(len(day),.5)
        for (i,k),w in zip(pos,prev[:,ln.index("l_exit")]/10000):
            if k==3:pan[i]=w
            if k==4:rec[i]=w
        day["l_recovery"]=rec;day["l_panic"]=pan
        day.to_csv(OUT/f"sellcal_{clock}.txt",sep=" ",index=False)
        ix=ds.get_indexer(pd.to_datetime(day.date));js=pd.Index(names).get_indexer(sy)
        with (OUT/f"quantiles_{clock}.bin").open("wb") as stream:
            for a in range(0,len(ix),64):np.ascontiguousarray(x[np.ix_(js,ix[a:a+64])].T,dtype="<u4").tofile(stream)
    print("Historical sell thresholds and sizing schedules ready.")

if __name__=="__main__":main()
