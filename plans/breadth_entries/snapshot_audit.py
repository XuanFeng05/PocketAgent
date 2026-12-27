"""Replay every proposed 20-day candidate with the original historical dashboard adapter.

This is deliberately outside the fast batch path. It validates point-in-time input access,
not agreement of the old trend signal with the contrarian hypothesis.
"""
from archive import OUT,np,pd,Market,library,bit
from engine import dates,screen,shock
from market import market,anchors
from dense import best
from session_limits import guard
import json,sys,time


def observations(m,f,extended=False):
    for period in ["full","old"]:
        main=set(anchors(f,*dates(m,period),20,0,"dual"))
        targets=(set().union(*(set(anchors(f,*dates(m,period),h,0,"dual")) for h in [5,10,60])) - main
                 if extended else main)
        for t in sorted(targets):
            a=m.bar[t]
            pool=screen(a,"ordinary")
            ids=np.flatnonzero(pool)
            ids=ids[np.argsort(a["d"][ids],kind="stable")]
            # Include two close misses per event as boundary controls.
            top=(len(ids)+4)//5
            for k,i in enumerate(ids[:top+2]):
                yield dict(period=period,t=t,i=int(i),date=str(m.days[t]),symbol=str(m.names[i]),
                           rank=k+1,total=len(ids),qualifies=k<top)


def check(lib,m,case):
    a=m.bar[case["t"],case["i"]]
    result=lib.load(case["symbol"],case["date"])
    plan=result["plan"]
    close=plan["price"]
    d=close/plan["e26"]-1
    rel=plan["atr"]/close
    # The individual page presents rounded values. Allow only the corresponding tolerance.
    eps=1.1e-5/max(.01,close)+2.e-7
    assert result["enabled"] and result["lag"]==0 and plan["asof"]==case["date"]
    assert abs(close-a["px"])<1e-4
    assert abs(d-a["d"])<eps and abs(rel-a["atr"])<eps
    assert abs(plan["volume_ratio"]-a["vol"])<=1.1e-5
    assert plan["week_end"]<=case["date"]
    assert d<-.10+eps and plan["volume_ratio"]<3.00001 and close>=2
    return dict(source=result["source"],trend=plan["signal"],asof=plan["asof"],price=close,
                ema26=plan["e26"],atr14=plan["atr"],v20=plan["volume_ratio"],week=plan["week_end"],
                err_d=abs(d-float(a["d"])),err_atr=abs(rel-float(a["atr"])))


def main():
    lib=library();m=Market();f=market(m)
    extended="--extended" in sys.argv
    prefix="additional_" if extended else ""
    cases=list(observations(m,f,extended))
    journal=OUT/(prefix+"asof")
    journal.mkdir(exist_ok=True)
    count=0;start=time.time();tables=[]
    print("prefix requests",len(cases),flush=True)
    for j in range(0,len(cases),100):
        guard()
        file=journal/f"batch_{j:05d}.csv"
        items=cases[j:j+100]
        if file.is_file() and "--resume" in sys.argv and "trend" in pd.read_csv(file,nrows=0):
            part=pd.read_csv(file)
            assert part.symbol.tolist()==[x["symbol"] for x in items] and len(part)==len(items)
        else:
            rows=[]
            for event in items:
                guard()
                try:
                    result=check(lib,m,event)
                    rows.append({**event,**result,"error":""})
                except Exception as err:
                    if j==0 and not rows:raise
                    rows.append({**event,"error":repr(err)})
            part=pd.DataFrame(rows)
            part.to_csv(file,index=False)
        tables.append(part)
        count+=len(part)
        if not j%500 or j+100>=len(cases):
            print(count,round(time.time()-start,1),"s",sum(int(a.error.fillna("").ne("").sum()) for a in tables),"mismatches",flush=True)
        if "--pilot" in sys.argv and j>=0:return
    d=pd.concat(tables,ignore_index=True)
    d.to_csv(OUT/(prefix+"asof_snapshots.csv"),index=False)
    errors=d.error.fillna("").ne("")
    a=d[d.qualifies]
    print(d.groupby(["period","qualifies"]).size())
    if "trend" in a:print(a.groupby(["period","trend"]).size())
    if errors.any():
        print(d[errors].head(4).to_string())
        raise ValueError("unresolved point-in-time discrepancies")
    summary=dict(requests=len(d),included=len(a),boundary=int((~d.qualifies).sum()),errors=int(errors.sum()),
                 projection_error=float(d.err_d.max()),atr_error=float(d.err_atr.max()))
    (OUT/(prefix+"snapshot_checks.json")).write_text(json.dumps(summary,indent=2),encoding="utf8")


if __name__=="__main__":main()
