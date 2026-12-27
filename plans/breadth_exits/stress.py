"""Execution, path, and horizon sensitivity. Preserve all entries throughout."""
from evaluate import Ledger,np,pd,H,OUT,drawdown
from extra import Extra
from tape import Market,COST

TESTS={
    "primary":{},"high_first":{"order":"high_first"},"strict5":{"strict":True},
    "fee30":{"entry_fee":.003,"exit_fee":.003},
    "extra20":{"friction":.002},"extra50":{"friction":.005},
    "release":{"unlock":True},"ignore_first_peak":{"peak_start":2},
    "close_only":{"close_only":True},"fractional_tick":{"no_ticks":True},
}
FOCUS=["hold20","tp5","tp8","tp10","tp15","tp20","tp25","tp30","tp40","tpA6","sl5","sl8","sl10","sl15",
       "box10_15","box20_10","box15_10","box10_10","box15_8","tr10_8","prior10_8","trailstop10_8",
       "trailstop15_8","trailstop20_10","atrdual2_100","be10","userATR","atr1_25","ema13","ema26",
       "fixedmean","hot","brelapse","fast1_10","fast3_8","fast3_10","own1_15","own1_20","hybrid10_sl8",
       "hybrid10_sl10","wide5","closeTR10_8","closeSL5","closeSL10","time5","time10","time15","fail5_0"]


def beyond(ledger,cap=60):
    """First subsequent *sellable* opening; only used after the common 20-day comparison."""
    m=Market()
    b=ledger.t
    unresolved=ledger.reference.residual
    extra=np.full(len(ledger.e),np.nan)
    delay=np.zeros(len(extra),int)
    cl=np.full(len(extra),np.nan)
    for i in np.flatnonzero(unresolved):
        j=ledger.events.t.iat[ledger.e[i]]+H
        k=b["s"][i]
        for u in range(j+1,min(j+cap+1,len(m.dates))):
            if m.bar[u,k]["blocked"]:break
            q=m.bar[u,k]
            if q["op"]<=0:continue
            p=.2 if m.star[k] or (m.gem[k] and m.days[u]>="2020-08-24") else .10
            limit=np.floor(100*q["op"]/(1+q["gap"])*(1-p)+.5000001)/100
            if q["op"]>limit+1e-7:
                extra[i]=q["o"]/b["entry_q"][i]*COST-1.
                delay[i]=u-j
                cl[i]=q["op"]
                break
    pd.DataFrame(dict(symbol=ledger.y.symbol,date=ledger.y.date,period=ledger.y.period,
        waiting=delay,actual_open=cl,after=extra,mark20=ledger.base))[unresolved].to_csv(
            OUT/"blocked_terminal.csv",index=False)
    return extra,delay


def run():
    ledger=Ledger();e=Extra(ledger)
    extra,wait=beyond(ledger)
    tables=[]
    for test,params in TESTS.items():
        baseline=None
        for key in FOCUS:
            result=e.make(key,**params)
            a=ledger.rows(result)
            a["rule"]=key;a["test"]=test
            # Hypothetical late sale where a mark had to substitute for a sale. Unknown
            # future (never quoted or archive end) keeps the common mark, counted separately.
            if test=="primary":
                alt=np.where(result.residual&np.isfinite(extra),extra,result.path[-1])
                a["late_ret"]=ledger.mean(alt)
                a["known_late"]=ledger.add(result.residual&np.isfinite(extra))
                a["unknown_late"]=ledger.add(result.residual&~np.isfinite(extra))
                a["writeoff"]=ledger.mean(np.where(result.residual,-1,result.path[-1]))
                # Paired day-20 cohort known to have a normal close, excluding those
                # selected *only* because an earlier sale was possible.
                match=ledger.active&~ledger.reference.residual
                a["paired"]=ledger.mean(result.path[-1],match)
                a["paired_dd"]=drawdown(1+ledger.mean(result.path,match))
                a["lock_saves"]=ledger.add(ledger.reference.residual&~result.residual)
            if key=="hold20":baseline=a.copy()
            a["paired_change"]=a.ret-baseline.ret
            a["paired_change_dd"]=a.dd-baseline.dd
            tables.append(a)
        print(test,flush=True)
    df=pd.concat(tables,ignore_index=True)
    df.to_parquet(OUT/"stress_events.parquet",index=False)
    rows=[]
    for p in ["full","old","recent","early","late"]:
        f=df[df.event.isin(ledger.events[ledger.events["is_"+p]].event)]
        for (key,test),d in f.groupby(["rule","test"]):
            r=dict(period=p,rule=key,test=test,ret=d.ret.mean(),win=d.win.mean(),dd=d.dd.mean(),
                maxdd=d.dd.max(),exceed=int((d.dd>.15).sum()),ret_delta=d.paired_change.mean(),
                dd_delta=d.paired_change_dd.mean(),worst=d.ret.min(),min_path=d.max_loss.min(),
                lock=int(d.stuck.sum()),mark_only=int(d.residual.sum()))
            if test=="primary":
                for k in ["known_late","unknown_late","lock_saves"]:r[k]=int(d[k].sum())
                for k in ["late_ret","writeoff","paired","paired_dd"]:r[k]=d[k].mean()
            rows.append(r)
    pd.DataFrame(rows).to_csv(OUT/"stress.csv",index=False)


if __name__=="__main__":run()
