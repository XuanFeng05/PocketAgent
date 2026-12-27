"""Lifetime cap x protective order experiments. Hold entry set constant across all horizons."""
from dataclasses import replace
import sys
from evaluate import Ledger,PATHS
from rules import LOOKUP,Rule
from sell import simulate
from tape import np,pd,Market,OUT,H,COST,drawdown,limit_fields
from engine import dates
from session_limits import guard

CAPS=(20,25,30,35,40,50,60)
N=max(CAPS)
LABELS=["hold20","tp5","tp8","tp10","tp15","tp20","tp25","tp30","tp40","tpA2","tpA3","tpA4","tpA6",
        "box10_10","box10_15","box15_10","box15_15","box20_10","box20_15","box30_10","box30_15",
        "sl10","sl15","be10","be20","tr10_8","tr15_8","tr20_10","atr2_150","atr3_200",
        "trailstop10_8","trailstop20_10","userATR","fixedmean","closeTP10","closeTP20"]
PLANS={k:LOOKUP[k] for k in LABELS}
for a in (12,18,22):
    PLANS["tp"+str(a)]=Rule("tp"+str(a),"固定止盈",f"上涨 {a}% 止盈",take=a*.01)
for a in (10,15,20,25,30,40):
    PLANS["pct_"+str(a)]=Rule("pct_"+str(a),"固定双边",f"止盈 {a}% / 止损 12%",take=.01*a,stop=.12)
for a,b in ((10,20),(15,20),(20,20),(25,15),(25,20),(30,20),(40,15),(40,20)):
    key=f"budget{a}_{b}"
    PLANS[key]=Rule(key,"固定双边",f"止盈 {a}% / 止损 {b}%",take=.01*a,stop=.01*b)


class Long:
    def __init__(self):
        s=self.s=Ledger()
        m=self.m=Market()
        self.dates=s.events.copy()
        n=len(s.e)
        tape={}
        for name in ["o","h","l","c","quoted","blocked","limit","strict","tick","valuation"]:
            tape[name]=np.zeros((N,n),dtype=s.t[name].dtype)
            tape[name][:H]=s.t[name]
        for name in ("active","original_mean","signal_atr"):
            tape[name]=s.t[name].copy()
        for r in s.events.itertuples():
            mask=s.e==r.event
            t=r.t
            if t+N >= (m.cut if t<m.cut else m.end):continue
            ids=s.t["s"][mask]
            op=s.t["entry_q"][mask]
            rec=m.bar[t+H+1:t+N+1,ids]
            quoted=rec["op"]>0
            tape["quoted"][H:,mask]=quoted
            tape["blocked"][H:,mask]=np.maximum.accumulate(rec["blocked"],axis=0).astype(bool)|tape["blocked"][H-1,mask]
            unit=np.divide(rec["o"],rec["op"],where=quoted,out=np.ones_like(rec["o"]))/op
            width=np.where(m.star[ids]|(m.gem[ids]&(m.days[t+H+1:t+N+1,None]>="2020-08-24")),.2,.1)
            ref=rec["op"]/(1+rec["gap"])
            tape["limit"][H:,mask]=np.floor(100*(1-width)*ref+.5000001)*unit/100
            tape["strict"][H:,mask]=np.floor(95*ref+.5000001)*unit/100
            tape["tick"][H:,mask]=unit*.01
            for k in ("o","c","h","l"):tape[k][H:,mask]=rec[k]/op
            previous=tape["valuation"][H-1,mask]
            for j in range(H,N):
                previous=np.where(tape["quoted"][j,mask],tape["c"][j,mask],previous)
                tape["valuation"][j,mask]=np.where(tape["blocked"][j,mask],0.,previous)
        # Unavailable windows are excluded by calendar date, not by future stock status.
        tape["tick"][tape["tick"]==0]=.01
        self.x=tape
    def feed(self,cap):
        return {k:v[:cap] if v.ndim==2 else v for k,v in self.x.items()}
    def subset(self,period,cap,spaced):
        lo,hi=dates(self.m,period)
        keep=[]
        prev=lo
        for row in self.s.events.itertuples():
            if lo<=row.t and row.t>=prev and row.t+N<hi:
                keep.append(row.event)
                if spaced:prev=row.t+cap
        return keep
    def apply(self,k,cap,order="low_first",**kwargs):
        return simulate(replace(PLANS[k],day=cap),self.feed(cap),mode=order,**kwargs)
    def get(self,k,cap,order="low_first",**kwargs):
        s=self.s
        z=self.apply(k,cap,order,**kwargs)
        path=s.mean(z.path)
        last=z.path[-1]
        return pd.DataFrame(dict(rule=k,cap=cap,order=order,event=s.events.event,
            ret=path[-1],dd=drawdown(1+path),win=s.mean(last>1e-8,s.active),hit=path[-1]>0,
            trough=np.minimum(path.min(0),0),days=s.mean(z.day,s.active),eq_days=s.mean(z.day/20,s.active),
            left=s.add(z.residual),blocked=s.add(z.locked>0),early=s.add(s.active&(z.day<cap)),
            delta=path[-1]-s.ref_rows.ret,dd_delta=drawdown(1+path)-s.ref_rows.dd,
            base=s.ref_rows.ret,base_dd=s.ref_rows.dd))


def report(l,frame):
    tables=[]
    for period in ["full","old","recent","early","late"]:
        for cap in CAPS:
            for spaced in (False,True):
                keep=l.subset(period,cap,spaced)
                a=frame[(frame.cap==cap)&frame.event.isin(keep)].copy()
                a["better"]=a.delta>1e-8
                a["exceed"]=a.dd>.15
                g=a.groupby(["rule","order"])
                q=g["ret dd win hit days eq_days delta dd_delta base base_dd better".split()].mean()
                q["events"]=g.size()
                q["maxdd"]=g.dd.max()
                q["reference_maxdd"]=g.base_dd.max()
                q["worst"]=g.ret.min()
                q["trough"]=g.trough.min()
                q["exceed"]=g.exceed.sum()
                q["omit_best"]=(g.delta.sum()-g.delta.max())/(g.size()-1)
                q["delta_med"]=g.delta.median()
                q["residual"]=g.left.sum()
                q["delta_maxdd"]=q.maxdd-q.reference_maxdd
                q["dominates"]=(q.delta>1e-8)&(q.dd_delta< -1e-8)&(q.delta_maxdd< -1e-8)
                q=q.reset_index()
                q["label"]=q.rule.map(lambda k:"固定持有" if k=="hold20" else PLANS[k].label)
                tables.append(q.assign(period=period,cap=cap,sample="spaced" if spaced else "matched"))
    return pd.concat(tables,ignore_index=True)


def main():
    l=Long()
    frames=[]
    for cap in CAPS:
        for k,rule in PLANS.items():
            guard()
            r=l.get(k,cap)
            frames.append(r)
            if rule.trail or rule.trail_atr or rule.breakeven or (rule.stop and rule.take):
                frames.append(l.get(k,cap,"high_first"))
            else:
                frames.append(r.assign(order="high_first"))
        print(cap,len(frames),flush=True)
    x=pd.concat(frames,ignore_index=True)
    u=x[x.event.isin(l.subset("full",N,False))|x.event.isin(l.subset("old",N,False))]
    u.to_parquet(OUT/"cap_events.parquet",index=False)
    result=report(l,u)
    result.to_csv(OUT/"cap_metrics.csv",index=False,encoding="utf-8-sig")
    print(result.query("period=='full' & order=='low_first'").groupby(["cap","sample"]).dominates.sum())


if __name__=="__main__":main()
