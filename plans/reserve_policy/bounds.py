"""Exact, optimistic event-local high/low timing bounds; uses only archived bars."""
import numpy as np
import pandas as pd

from study_policy import HERE,OUT,PANEL,PERIODS,load,annual_span,dump


def main():
    names,dates,p=load(PANEL);E=pd.read_csv(HERE/"trade_dates.csv");buy=dates.get_indexer(pd.to_datetime(E.entry))
    warm=np.full(len(names),len(dates))
    for j in range(len(names)):
        valid=np.flatnonzero(p["volume"][j]>0)
        if len(valid)>=100:warm[j]=valid[99]
    records=[];cases=[];audit=0
    for tag,(a,b) in PERIODS.items():
        first=dates.searchsorted(pd.Timestamp(a));last=dates.searchsorted(pd.Timestamp(b),side="right")-1
        ref=pd.read_parquet(OUT/f"actual_{tag}.parquet",filters=[("rule","==","announce10"),("account","==","alone"),("mode","==",3)]).set_index("symbol").loc[names]
        growth=np.ones((3,len(names)));hl=p["high"];lo=p["low"];v=p["volume"]
        for t in buy[(buy>=first)&(buy<=last)]:
            ready=(warm<t)&(v[:,t-1]>0)&(v[:,t]>0);entry=p["open"][:,t]
            for i,h in enumerate((10,20)):
                high=np.zeros(len(names))
                for k in range(t+1,min(last,t+h)+1):high=np.maximum(high,np.where(v[:,k]>0,hl[:,k],0.))
                with np.errstate(invalid="ignore",divide="ignore"):
                    best=np.where(ready,np.maximum(1,high/entry*.999/1.001),1.)
                growth[i]*=best
            # A purchase before today's sale is prohibited. New candidate
            # purchase prices enter the minimum only after considering today's exit.
            cheapest=np.full(len(names),np.inf);best=np.ones(len(names))
            for k in range(t,min(last,t+39)+1):
                closeable=(v[:,k]>0)&np.isfinite(cheapest)
                best[closeable]=np.maximum(best[closeable],hl[closeable,k]/cheapest[closeable]*.999/1.001)
                if k<t+20:
                    able=(warm<k)&(v[:,k]>0)&(v[:,k-1]>0)
                    cheapest=np.minimum(cheapest,np.where(able,lo[:,k],np.inf))
            growth[2]*=best
            # Independent exhaustive check on selected names with a single fully
            # funded trade; especially useful around suspended days.
            for j in (0,10,100,500,1200):
                maximum=1.
                for k in range(t,min(last,t+19)+1):
                    if not (warm[j]<k and v[j,k]>0 and v[j,k-1]>0):continue
                    r=np.arange(k+1,min(last,t+39)+1);r=r[v[j,r]>0]
                    if len(r):maximum=max(maximum,hl[j,r].max()/lo[j,k]*.999/1.001)
                assert abs(maximum-best[j])<1e-10;audit+=1
        assert (growth[1]>=growth[0]-1e-10).all() and (growth[2]>=growth[1]-1e-10).all()
        for pop,mask in [("inception",ref.ready.eq(1)),("observed",ref.quoted.gt(0))]:
            yrs=annual_span(a,b)
            for i,key in enumerate(("given_open_10_market_days","given_open_20_market_days","best_pair_in_40")):
                rate=growth[i,mask]**(1/yrs)-1
                records.append(dict(period=tag,sample=pop,allowed=key,n=len(rate),median_cagr=np.median(rate),
                       can_exceed20=int((rate>.2).sum()),cannot=int((rate<=.2).sum())))
                if pop=="inception" and tag=="main":
                    for name in ("002290.SZ","688599.SH"):
                        j=list(names).index(name);cases.append(dict(symbol=name,upper=key,cagr=growth[i,j]**(1/yrs)-1))
    pd.DataFrame(records).to_csv(HERE/"price_bounds.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(cases).to_csv(HERE/"bound_examples.csv",index=False,encoding="utf-8-sig")
    dump(HERE/"bound_checks.json",dict(real_stock_event_exhaustions=audit))
    print(audit,"exhaustive comparisons")


if __name__=="__main__":main()
