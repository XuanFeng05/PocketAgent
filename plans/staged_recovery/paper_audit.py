"""Independent paper outcomes and truncation of the history-weight information set."""
import numpy as np
import pandas as pd
from study_stage import HERE,OUT,PRIOR,PREVIOUS,BASE,dump
from past_event import load,KINDS,event_book,weights,NAMES
from staged_audit import simulate


def main():
    sy,ds,p=load(BASE/"lifetime");n=len(sy)
    sch=pd.read_csv(PRIOR/"failure_lifetime.txt",sep=" ");idx=sch["index"].to_numpy();ma=pd.Series(idx).rolling(20,min_periods=1).mean().to_numpy()
    original=sch.nat_pre_both.to_numpy();low=np.load(OUT/"price_low.npy",mmap_mode="r")
    raw=np.memmap(PREVIOUS/"raw_lifetime.bin",dtype="<f8",mode="r",shape=(len(ds),n))
    result=pd.read_csv(HERE/"event_history.csv",parse_dates=["entry","mature"])
    rng=np.random.default_rng(12336);paper_error=0.;count=0;row_error=0.
    valid=p["volume"]>0;first=np.full(n,len(ds))
    for j in range(n):
        v=np.flatnonzero(valid[j])
        if len(v)>=100:first[j]=v[99]
    for kind in range(5):
        sample=result[(result.kind==KINDS[kind])&(result.group==0)&(result.entry>="1997")]
        picks=sample.iloc[np.linspace(0,len(sample)-1,3,dtype=int)]
        for ref in picks.itertuples():
            t=ds.get_loc(ref.entry);elite=(first<t)&valid[:,t-1]
            forbidden=np.zeros(n,bool)
            for j in np.flatnonzero(elite):
                # Scan back in trading observations, including suspensions.
                ix=np.flatnonzero(valid[j,:t])[-20:]
                cents=np.rint(100*raw[ix,j]*p["close"][j,ix]/p["open"][j,ix])
                forbidden[j]=bool((cents<=100).any())
            js,net,dd,bought=event_book(t,kind,elite,forbidden,p,idx,ma,original,low,len(ds)-1)
            row=np.array([np.median(net),np.mean(net>1e-10),net.mean(),(net**2).mean(),np.quantile(dd,.80)])
            expected=np.array([ref.median,ref.win,ref.mean,ref.mean_square,ref.q80_dd])
            row_error=max(row_error,np.max(abs(row-expected)))
            assert len(net)==ref.n and bought.sum()==ref.buys and np.max(abs(row-expected))<1e-10
            orders=np.zeros(len(ds),int);wash=orders.copy();extra=orders.copy()
            if kind<=2:
                orders[t]=original[t];d=t+1+np.flatnonzero(original[t+1:]<0)[0];orders[d]=original[d]
            elif kind==3:wash[t-1]=1
            else:extra[t-1]=1
            for q in rng.choice(len(js),min(8,len(js)),replace=False):
                j=js[q];f=np.column_stack([p[k][j] for k in ("open","high","low","close","volume","flags")])
                prior=np.r_[False,low[j,:-1]];recent=np.zeros(len(ds),bool);recent[t]=forbidden[j]
                x=(ds,f,idx,ma,orders,wash,extra,prior,recent,raw[:,j],t-1,t-1,t+61)
                rr,_,_=simulate(sy[j],"full","cluster",2,x,{}, {},shared={(t,kind):1.},capital=1.)
                dif=max(abs(net[q]-(rr["nav"]-1)),abs(dd[q]-rr["mdd"]));assert dif<1e-9,(ds[t],kind,sy[j],dif)
                paper_error=max(paper_error,dif);count+=1
    group=np.array([-1,0,1,2],dtype=np.int8);checks=0
    from collections import defaultdict
    for date in pd.to_datetime(["1999-04-01","2008-09-22","2014-10-09","2022-04-28","2025-04-10","2026-10-26"]):
        cut=result[result.mature<date]
        for k in range(5):
            def book(table):
                h=defaultdict(list)
                known=table[(table.kind==KINDS[k]) & (table.mature<date)].sort_values("entry")
                for g,part in known.groupby("group"):
                    h[(k,g)]=list(part[["median","win","mean","mean_square","q80_dd"]].to_numpy())
                return weights(k,group,group[::-1],h)
            damaged=result.copy()
            damaged.loc[damaged.mature>=date,["median","win","mean","mean_square","q80_dd"]]=42.
            np.testing.assert_array_equal(book(result),book(cut))
            np.testing.assert_array_equal(book(result),book(damaged));checks+=1
    dump(HERE/"paper_checks.json",dict(standalone_stock_outcomes=count,max_error=paper_error,pooled_rows=15,
                        max_summary_error=row_error,future_mask_checks=checks))
    print(count,paper_error,row_error,checks)


if __name__=="__main__":main()
