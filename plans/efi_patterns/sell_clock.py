"""Does waiting for a larger-volume sell alert improve the actual exit quote?"""
from force_bench import *
from pairing import load_sets,combined,bounds
from prompts import throttle
from realtime import (History,LONG,SHORT,Policy,run as play,pack,FAILED,counters,replay)


def grade_clock(q,a,b,sets):
    """-1 unknown, 0 no twofold volume, 1 first, 2 repeat. Never read a future alert."""
    z=sets["balanced"][1]
    loc=a["s"].astype("i4")*q.T+a["t"]
    at=np.minimum(len(a)-1,np.searchsorted(loc,z))
    known=(loc[at]==z)&(b["complete40"][at]>0)
    v=b["shock"][at]>0
    grade=np.where(known,np.where(v,1+(b["v_time20"][at]>0).astype(int),0),-1).astype("i1")
    tier=np.where(np.isin(z,sets["original"][1]),1,np.where(np.isin(z,sets["extra"][1]),2,3))
    return z,grade,tier,at


def delayed(q,period,buys,z,grade,days,gate):
    lo,hi=q.span(period)
    # Known at signal close; the interval must fit even if no additional signal arrives.
    starts=q.restrict(z[grade==0],period,right=days+1)
    starts=throttle(starts,q.T,days+1,maximum=0,window=days+1)
    next_event,kind=combined(buys,z[grade>=gate])
    when=np.searchsorted(next_event,starts,side="right")
    stop=np.minimum(when,len(next_event)-1)
    active=(when<len(next_event))&(next_event[stop]//q.T==starts//q.T)&(next_event[stop]-starts<=days)
    due=np.where(active,next_event[stop]+1,starts+1+days)
    mode=np.where(active,np.where(kind[stop]>0,"opposite","high"),"time")
    rows=[]
    for a,b,reason in zip(starts.tolist(),due.tolist(),mode.tolist()):
        end=(a//q.T)*q.T+hi
        eligible=(q.flat["flag"][a+1]&SELL)!=0
        j=b
        while j<end and not (q.flat["flag"][j]&SELL):j+=1
        valid=eligible and j<end and not (q.flat["flag"][a+2:j+1]&BLOCK).any()
        if valid:
            p=q.flat["op"][a+1];change=q.flat["op"][j]/p-1.
        else:change=np.nan
        rows.append(dict(period=period,side=-1,days=days,gate=gate,s=a//q.T,t=a%q.T,
             base=a%q.T+1,exit=j%q.T if j<end else -1,why=reason,blocked=int(j>b),entry_ok=eligible,
             elapsed=j-a-1,valid=valid,change=change))
    return pd.DataFrame(rows)


def wait_results(q,pair,z,grade):
    allrows=[];raw=[]
    for p in ["test","early","late","full","old","middle"]:
        lo,hi=q.span(p)
        for h in (5,10,20):
            for grade_min in [1,2]:
                a=delayed(q,p,pair[0],z,grade,h,grade_min)
                if p=="test":raw.append(a)
                v=a[a.valid]
                for reason in ("all","high","time","opposite"):
                    x=v if reason=="all" else v[v.why==reason]
                    if x.empty:continue
                    dt=x.groupby("t").change.mean().reindex(np.arange(lo,hi-h-1)).to_numpy()
                    valid=hac(dt,max(2*h,20))
                    valid["paired_days"]=valid.pop("days")
                    allrows.append(dict(period=p,horizon=h,gate=grade_min,scope=reason,attempts=len(a),
                        missed=int((~a.valid).sum()),n=len(x),event=x.change.mean(),median=x.change.median(),
                        better=(x.change>1e-12).mean(),worse=(x.change< -1e-12).mean(),
                        worse10=(x.change<=-.10).mean(),better10=(x.change>=.10).mean(),
                        high_rate=(v.why=="high").mean(),p05=x.change.quantile(.05),
                        p95=x.change.quantile(.95),lag=x.elapsed.median(),blocked=x.blocked.sum(),**valid))
    d=pd.DataFrame(allrows)
    save(d,"wait_sells")
    pd.concat(raw,ignore_index=True).to_parquet(OUT/"sell_wait_ledger.parquet",index=False)
    print(d.query("period=='test' and scope=='all'")[
        "horizon gate n missed high_rate event median better worse10 better10 diff lo hi".split()].round(4).to_string(index=False),flush=True)


def entry_only(q,pair,active,period,key):
    """Exits still use all sell signals. Only an opening short is screened."""
    lo,hi=q.span(period)
    policy=Policy("selective","多单仍按任意反向退出",sell="soft",cap=20,short_cap=60)
    arrays=[q.restrict(a,period) for a in (*pair,active)]
    ranges=[np.searchsorted(a,np.arange(q.S+1)*q.T) for a in arrays]
    records=[];miss=[]
    for s in np.flatnonzero((np.diff(ranges[0])+np.diff(ranges[1]))>0):
        path=History(q.bars[s])
        buy,sell,opening=[(a[rr[s]:rr[s+1]]%q.T).astype("i8") for a,rr in zip(arrays,ranges)]
        path.raw[LONG]=buy;path.raw[SHORT]=opening
        path.raw["either"]=sell
        rows,blocked=play(path,int(s),lo,hi,policy,"switch",True)
        records+=rows;miss+=blocked
    raw=pack(records,period)
    failed=pd.DataFrame(miss,columns=FAILED)
    if period=="test":raw.to_parquet(OUT/("entry_"+key+".parquet"),index=False)
    return [dict(rule=key,period=period,method="entry",**row) for row in counters(raw,failed)]


def simulate(q,pair,z,grade):
    results=[]
    for p in ["test","early","late","full","old","middle"]:
        for key,threshold in (("baseline",0),("loud",1),("cluster",2)):
            # Insufficient history must not be guessed to be low volume.
            selected=z[(grade<0)|(grade>=threshold)]
            results.extend(replay(q,(pair[0],selected),p,key,"limits"))
            if key!="baseline":
                results.extend(entry_only(q,pair,selected,p,key))
        save(pd.DataFrame(results),"trade_filter")
        print("simulated",p,flush=True)
    d=pd.DataFrame(results)
    print(d.query("period=='test' and scope=='priced'")[[
        "rule","side","method","n","net","win","per_date","p05","blown","marked"]].round(4).to_string(index=False))


if __name__=="__main__":
    q=Study();sets=load_sets(True,True,True)
    z,g,_,_=grade_clock(q,events(),bench(),sets)
    wait_results(q,sets["balanced"],z,g)
    simulate(q,sets["balanced"],z,g)
