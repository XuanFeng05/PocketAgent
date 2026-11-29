import numpy as np
import pandas as pd
from peer_data import HERE,OUT,BASE,load,dump
from peer_audit import accounts


def validate_bits():
    sy,ds,p=load(BASE/"lifetime")
    data=np.load(OUT/"sale.npy",mmap_mode="r");groups=np.load(OUT/"groups.npz")
    market=pd.read_csv(BASE/"lifetime/market.txt",sep=" ")
    mr=market.ew_return.to_numpy();wash=market.wash.to_numpy(bool)
    quarters=ds.to_period("Q")
    checked=0
    for name in ("002290.SZ","000001.SZ","688599.SH","601398.SH","300750.SZ","600036.SH"):
        j=list(sy).index(name)
        for quarter in quarters[(ds>="2022")&(ds<"2026")].unique():
            ts=np.flatnonzero(quarters==quarter);a=ts[0]-5;b=ts[-1]+1;words=np.zeros(len(ts),int)
            for rnd in (False,True):
                peers=groups[str(quarter.ordinal)+("r" if rnd else "p")][j]
                ids=np.r_[peers[peers>=0],j]
                c=np.where(p["volume"][ids,a:b]>0,p["close"][ids,a:b],np.nan)
                r=pd.DataFrame(c.T,index=ds[a:b]).pct_change(fill_method=None)
                rel=r.add(1).div(1+mr[a:b],axis=0)-1
                five=(1+rel).rolling(5).apply(np.prod,raw=True)-1
                prev=slow=-999
                for k,t in enumerate(ts):
                    date=ds[t].strftime("%m-%d")
                    if "01-15"<=date<="03-15" or "09-20"<=date<="10-20":
                        prev=slow=-999;continue
                    if wash[t]:continue
                    f=r.iloc[k+5].to_numpy();off=rel.iloc[k+5].to_numpy();five_t=five.iloc[k+5].to_numpy()
                    other=f[:-1];rstock=f[-1];osm=off[:-1];medium=five_t[:-1]
                    good=np.isfinite(other);ok5=np.isfinite(medium)
                    acute=absolute=severe=recovery=False;med=0.
                    if good.sum()>=5:
                        peers_day=other[good];med=np.median(peers_day)
                        absolute=np.isfinite(rstock) and med<=-.03 and np.mean(peers_day<0)>=.8
                        acute=absolute and np.median(osm[good])<=-.02
                        severe=acute and med<=-.05
                        recovery=rstock>0 and med>0 and np.mean(peers_day>0)>=.6
                    drift=(ok5.sum()>=5 and five_t[-1]<=-.04 and np.median(medium[ok5])<=-.06 and np.mean(medium[ok5]<0)>=.8)
                    recovered=t-prev<=3 and recovery;slow_ok=t-slow<=3 and recovery
                    if recovered:prev=-999
                    if slow_ok:slow=-999
                    if acute:prev=t
                    if drift:slow=t
                    bits=([acute,acute and rstock<=-.02,acute and rstock>=med+.02,recovered,severe,absolute,drift,slow_ok]
                          if not rnd else [acute,recovered,drift])
                    for loc,active in enumerate(bits):
                        if active:words[k]|=1<<(loc+(8 if rnd else 0))
            bad=words!=data[j,ts]
            if bad.any():
                at=np.flatnonzero(bad)[0];raise AssertionError((name,str(ds[ts[at]].date()),int(words[at]),int(data[j,ts[at]])))
            checked+=len(ts)
    return checked


if __name__=="__main__":
    result={"independent_selloff_words":validate_bits(),"downside":accounts("sale"),"dynamic_exits":accounts("exits")}
    dump(HERE/"sale_audit.json",result);print(result)
