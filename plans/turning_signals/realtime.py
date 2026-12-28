"""Decision-time counterfactuals; no node or reference-pivot input to execution."""
from turns import *
from pairing import load_sets,combined,silence,PERIODS
from pair_engine import Path as History, Policy, run, FAILED
from pair_study import pack,measures

SWITCH=Policy("live","首次反向")
CAPPED=Policy("limits","反向或多20空60",cap=20,short_cap=60)
STRESS=Policy("strict","反向或多20空60，5%价格边界",cap=20,short_cap=60,strict=True)
QUOTE=Policy("borrow","反向或多20空60，开空检查参考价",cap=20,short_cap=60,price_test=True)
CASES={"live":(0,SWITCH),"quiet1":(1,SWITCH),"quiet3":(3,SWITCH),"quiet5":(5,SWITCH),
       "limits":(0,CAPPED),"strict":(0,STRESS),"borrow":(0,QUOTE)}


def counters(x,bad):
    result=[]
    for side in [1,-1]:
        part=x[x.side==side]
        fail=bad[bad.side==side]
        counts=dict(legs=len(part),missed=len(fail),pending=int((fail.reason=="not_yet").sum()),
                    isolated=int(part.status.eq("isolated").sum()),
                    marked=int(part.status.eq("marked").sum()),stale_count=int(part.status.eq("stale").sum()),
                    finished=int(part.status.eq("closed").sum()),timeouts=int((part.reason=="time").sum()))
        for scope,mask in [("priced",part.net.notna()),("closed",part.status.eq("closed"))]:
            valid=part[mask]
            if valid.empty:continue
            result.append(dict(side=side,scope=scope,**counts,**measures(valid)))
    return result


def replay(q,pair,period,key,case,retain=False):
    lo,hi=q.span(period)
    wait,policy=CASES[case]
    z,d=combined(*(q.restrict(k,period) for k in pair))
    z,d=silence(z,d,q.T,wait,hi)
    cuts=np.searchsorted(z,np.arange(q.S+1)*q.T)
    a=[];b=[]
    for s in np.flatnonzero(np.diff(cuts)):
        sl=slice(cuts[s],cuts[s+1])
        dates=(z[sl]%q.T).astype(np.int64)
        kind=d[sl]
        path=History(q.bars[s])
        path.raw[LONG]=dates[kind==1]
        path.raw[SHORT]=dates[kind==-1]
        rows,failed=run(path,int(s),lo,hi,policy,"switch",True)
        a.extend(rows);b.extend(failed)
    x=pack(a,period).assign(rule=key,method=case)
    bad=pd.DataFrame(b,columns=FAILED).assign(rule=key,period=period,method=case)
    if retain:
        x.to_parquet(OUT/f"live_{period}_{key}_{case}.parquet",index=False)
        bad.to_parquet(OUT/f"miss_{period}_{key}_{case}.parquet",index=False)
    return [dict(rule=key,period=period,method=case,**row) for row in counters(x,bad)]


def simulate(q,sets,periods=PERIODS,prefix=""):
    result=[];start=time.monotonic()
    for period in periods:
        for key,pair in sets.items():
            cases=["live","limits"]
            if key not in ("equal","wide","cap3","watch") and period in ("test","full","late"):
                cases=list(CASES)
            for case in cases:
                keep=period in ("full","test") and case in ["live","limits"]
                result.extend(replay(q,pair,period,key,case,keep))
            save(pd.DataFrame(result),prefix+"online")
            print(period,key,round(time.monotonic()-start,1),flush=True)
    print(pd.DataFrame(result).query("period=='test' and scope=='priced' and rule=='focus'")[
           "rule method side n win net median med_days marked stale_count".split()].round(4).to_string(index=False))


if __name__=="__main__":simulate(Study(),load_sets(True,longer=True),["test","full","late","recent","early","middle","old"])
