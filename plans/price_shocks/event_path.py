"""Split the return before a next-open order from subsequent, tradable returns."""
import numpy as np
import pandas as pd
from shocks import HERE,OUT,BASE,PERIODS,load,calendar_mask,limit_ratio

BITS={"volume_close":0,"quiet_close":2,"failed":3,"breakout":4,"limit_proxy":6,"one_price":7}


def main():
    names,ds,p=load(BASE/"lifetime")
    tape=np.load(OUT/"bits.npy",mmap_mode="r")
    allow=calendar_mask(ds)
    rec=[]
    for j,name in enumerate(names):
        valid=p["volume"][j]>0;h=p["high"][j];l=p["low"][j];c=p["close"][j];o=p["open"][j]
        for key,bit in BITS.items():
            candidates=np.flatnonzero((tape[j]&(1<<bit))>0);last=-100;hits=[]
            for t in candidates:
                if t-last>10:hits.append(t);last=t
            t=np.array(hits,int);t=t[(t+2<len(ds))]
            if not len(t):continue
            t=t[allow[t+1]&valid[t+1]]
            if not len(t):continue
            g=o[t+1]/c[t]-1;one=(abs(h[t+1]-l[t+1])<1e-9)&(g>.047)
            # Capped cohorts for the diagnostic are adjusted-price comparisons.
            # The funded book uses the exact prior raw close and cent tick.
            capped=(g<=.02+1e-9)&~one
            next_mark=np.where(valid[t+2],o[t+2],np.where(p["flags"][j,t+2]==2,0.,c[t+1]))
            rec.append(pd.DataFrame(dict(symbol=name,rule=key,date=ds[t],resolved=ds[t+2],gap=g,intraday=c[t+1]/o[t+1]-1,
                   first_overnight=next_mark/c[t+1]-1,t1_net=next_mark/o[t+1]*(.999/1.001)-1,capped=capped,one_price=one)))
    data=pd.concat(rec,ignore_index=True);data.to_parquet(OUT/"shock_paths.parquet",index=False)
    rows=[]
    for tag,(start,end,_) in PERIODS.items():
        d=data[data.date.between(pd.Timestamp(start),pd.Timestamp(end))&data.resolved.le(pd.Timestamp(end))]
        for key,g in d.groupby("rule"):
            for desc,view in [("all_quoted",g),("within2",g[g.capped]),("above_cap_or_locked",g[~g.capped])]:
                if view.empty:continue
                bydate=view.groupby("date")[["gap","intraday","first_overnight","t1_net"]].median()
                rows.append(dict(period=tag,rule=key,cohort=desc,events=len(view),market_dates=len(bydate),
                      fraction=len(view)/len(g),gap_median=view.gap.median(),day_median=view.intraday.median(),
                      overnight_median=view.first_overnight.median(),t1_net_median=view.t1_net.median(),
                      t1_net_mean=view.t1_net.mean(),t1_net_date_mean=bydate.t1_net.mean(),
                      gap_date_mean=bydate.gap.mean(),positive=(view.t1_net>0).mean()))
    pd.DataFrame(rows).to_csv(HERE/"event_paths.csv",index=False,encoding="utf-8-sig")


if __name__=="__main__":main()
