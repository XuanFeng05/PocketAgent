"""Per-symbol long-only, short-only and reversal simulations. Summaries do not compound legs."""
from pair_engine import (np,pd,Path,BASE,RULES,CAT,MODES,run,frame_legs,FAILED,
                         LONG,SHORT,NORMAL,ANCHOR,VALID,BUY,SELL,SHORT_OK)
from pair_data import OUT,Tape,dump,save_json
import time

PERIODS=["full","late","old","early","middle","recent"]
COMPACT=["reverse","cap20","time20","cap60","time60","normal","soft","follow","both_grade","nohot","quiet3","anchor","price_test"]


def cohort(tape):
    allframes=[];failed=[]
    start=time.monotonic()
    for region in PERIODS:
        lo,hi=tape.periods[region]
        rules=RULES if region=="full" else [CAT[k] for k in COMPACT]
        if region in ("early","middle","recent"):
            rules=[CAT[k] for k in ("reverse","cap20","time20","cap60","normal","soft")]
        tasks=[(r,mode) for r in rules for mode in (MODES if r==BASE or region=="full" else ["long","short"])]
        # Loop by security, with all modes following identical inputs for the same symbol.
        legs=[];misses=[]
        for s in range(len(tape.symbols)):
            x=tape.bars[s]
            if not (x["signal"][lo:hi]&(LONG|SHORT|NORMAL)).any():continue
            path=Path(x)
            for r,mode in tasks:
                z,u=run(path,s,lo,hi,r,mode,include_misses=r==BASE)
                legs.extend(z)
                misses.extend(u)
            if (s+1)%800==0:
                print(region,s+1,len(legs),round(time.monotonic()-start,1),flush=True)
            if len(legs)>=110000:
                allframes.append(pack(legs,region))
                legs=[]
        if legs:allframes.append(pack(legs,region))
        failed.append(pd.DataFrame(misses,columns=FAILED).assign(period=region))
        print("done",region,round(time.monotonic()-start,1),flush=True)
    a=pd.concat(allframes,ignore_index=True)
    bad=pd.concat(failed,ignore_index=True)
    a.to_parquet(OUT/"legs.parquet",index=False)
    bad.to_parquet(OUT/"missed.parquet",index=False)
    return a,bad


def pack(z,region):
    a=frame_legs(z)
    for k in ("s","signal","entry","opposite","due","stop","mark","days","repeat","first_repeat","final_repeat","wait","stale"):
        a[k]=a[k].astype("i2")
    for k in ("stuck","jump","side"):a[k]=a[k].astype("i1")
    return a.assign(period=region)


def measures(f):
    if not len(f):return {}
    x=f.net.to_numpy()
    n=len(f)
    positive=x>1.e-12
    win=x[positive]
    neg=x[x< -1.e-12]
    c=f.groupby("signal").net
    byname=f.groupby("s").net.mean()
    q=np.quantile(x,[.05,.1,.5,.9,.95])
    days=f.days.to_numpy()
    return dict(n=n,names=len(byname),dates=f.signal.nunique(),net=x.mean(),median=q[2],
          win=positive.mean(),profit_win=win.mean() if len(win) else np.nan,
          profit_loss=-neg.mean() if len(neg) else np.nan,
          payoff=-win.mean()/neg.mean() if len(win)*len(neg)>0 else np.nan,
          pf=-win.sum()/neg.sum() if len(neg)>0 else np.nan,
          per_date=c.mean().mean(),win_date=f.assign(up=positive).groupby("signal").up.mean().mean(),
          per_name=byname.mean(),worst=x.min(),best=x.max(),p05=q[0],p10=q[1],p90=q[3],p95=q[4],
          loss20=(x<=-.2).mean(),blown=(x<=-1.).sum(),large=(x>=.2).mean(),
          med_days=np.median(days),mean_days=days.mean(),p90_days=np.quantile(days,.90),
          over20=(days>20).mean(),over60=(days>60).mean(),over250=(days>250).mean(),
          repeated=int(f.repeat.sum()),repeat_legs=int((f.repeat>0).sum()),blocked=int(f.stuck.sum()),
          jump=int(f.jump.sum()),fee30=(np.where(f.side==1,f.ratio*.997/1.003-1,.997-f.ratio*1.003)).mean(),
          borrow6=(x-np.where(f.side==-1,.06*days/250.,0.)).mean(),
          trim=np.clip(x,*np.quantile(x,[.01,.99])).mean())


def summarize(a,missed):
    rows=[]
    for (region,rule,mode,side),f in a.groupby(["period","rule","mode","side"],sort=False):
        closed=f.status.eq("closed")
        priced=f.net.notna()
        live=f.status.isin(["marked","stale"])
        for kind,mask in [("closed",closed),("marked",priced),("live",live)]:
            if not mask.any():continue
            base=dict(period=region,rule=rule,mode=mode,side=side,view=kind,
                      total=len(f),closed=int(closed.sum()),open_count=int(live.sum()),
                      unpriced=int((~priced).sum()),stale_count=int((f.status=="stale").sum()),
                      waits=int((f.reason.str.startswith("waiting")).sum()),
                      by_signal=int((closed&f.reason.isin(["opposite","quiet"])).sum()),
                      deadline=int((closed&f.reason.eq("time")).sum()))
            rows.append(dict(**base,**measures(f[mask])))
    summary=pd.DataFrame(rows)
    dump("summary",summary)
    dump("unfilled",missed.groupby(["period","mode","side","reason"]).size().rename("count").reset_index())
    print(summary.query("period=='full' & rule=='reverse'")[
        "mode side view total closed open_count unpriced stale_count win net median per_date med_days p90_days repeated".split()
        ].round(4).to_string(index=False))
    return summary


def main():
    tape=Tape()
    records,missed=cohort(tape)
    summary=summarize(records,missed)
    dump("policies",pd.DataFrame([r.__dict__ for r in RULES]))
    print("legs",len(records),"rows",len(summary),flush=True)


if __name__=="__main__":main()
