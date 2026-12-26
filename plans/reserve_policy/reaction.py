from concurrent.futures import ThreadPoolExecutor
import sys
import numpy as np
import pandas as pd
from study_policy import HERE,OUT,PERIODS,REPS,inputs,event_list,schedule,replay,summarize


def condition(dates,start,market):
    """Token dates are entry opens; confirmation uses only completed session(s) after that open."""
    start=np.array(sorted(start),int)
    strong=(market.rising.to_numpy()>=.70)&(market.ew_return.to_numpy()>=.015)
    up=market.rising.gt(.5);broad=(up.rolling(4).sum()>=3)&((1+market.ew_return).rolling(4).apply(np.prod,raw=True)>=1.02)
    bits=np.zeros(len(dates),np.uint64);records=[]
    for i,t in enumerate(start):
        stop=min(t+20,start[i+1] if i+1<len(start) else len(dates)-1)
        orders=[]
        for bit,mask,delay in [(0,strong,0),(1,broad.to_numpy(),3)]:
            found=np.flatnonzero(mask[t+delay:stop])
            entry=t+delay+int(found[0])+1 if len(found) else None
            if entry is not None:bits[entry]|=np.uint64(1<<bit)
            orders.append(entry)
        bits[t:t+10]|=np.uint64(8)
        if not(up[t] and market.ew_return[t]>0):bits[t+1:t+11]|=np.uint64(4)
        records.append(dict(initial=str(dates[t].date()),thrust=str(dates[orders[0]].date()) if orders[0] is not None else None,
                            persistent=str(dates[orders[1]].date()) if orders[1] is not None else None))
    return bits,records


def main():
    dates,market,core=inputs();o=pd.read_csv(HERE/"trade_dates.csv")
    idx=dates.get_indexer(pd.to_datetime(o.entry))
    bits,events=condition(dates,idx,market);schedule(core,bits,"reaction");pd.DataFrame(events).to_csv(HERE/"confirmations.csv",index=False,encoding="utf-8-sig")
    match=pd.read_csv(OUT/"matched_dates.csv")
    for col,bit in (("thrust",0),("persist",1)):
        tape=np.zeros(len(dates),np.uint64)
        for seed,g in match.groupby("seed"):
            controls,_=condition(dates,dates.get_indexer(pd.to_datetime(g.control)),market)
            tape|=((controls>>np.uint64(bit))&np.uint64(1))<<np.uint64(seed)
        schedule(core,tape,col+"_null")
    def run(job):
        tag,fl,op,count=job;a,b=PERIODS[tag]
        d=replay(a,b,fl+"_"+tag,fl,count,option=op)
        rows=summarize(d,tag,a,b)
        return [dict(calendar=fl,**r) for r in rows]
    jobs=[(tag,f,op,ct) for tag in PERIODS for f,op,ct in [("reaction","reaction",0),("thrust_null","batch",REPS),("persist_null","batch",REPS)]]
    with ThreadPoolExecutor(max_workers=2) as ex:rows=[r for batch in ex.map(run,jobs) for r in batch]
    frame=pd.DataFrame(rows)
    frame[frame.calendar.eq("reaction")].to_csv(HERE/"reaction_results.csv",index=False,encoding="utf-8-sig")
    frame[~frame.calendar.eq("reaction")].to_csv(HERE/"reaction_placebo.csv",index=False,encoding="utf-8-sig")


if __name__=="__main__":main()
