"""Data-quality overlays. Only reprice previously frozen observation windows."""
from reviewed_actions import Adjustments
from checks import Samples
from core import np,pd,OUT,save,summary,net_short,HORIZONS,SPANS,dates
from study import windows,locked
from matrix import C
from outcomes import Book
import time

def sources(m):
    base=OUT.parent/"all_ashare_20261129"
    meta=pd.read_parquet(base/"market_actions.parquet",columns=["symbol"])
    manifest=pd.read_csv(base/"universe.csv").set_index("symbol").loc[m.names]
    present=np.isin(m.names,meta.symbol.unique())
    applied=manifest.applied_actions_since_2010.to_numpy()>0
    return present,applied


def abnormal(m):
    """A limit violation can have legitimate causes. Treat it as a diagnostic, not a finding."""
    gap=np.zeros((m.end,len(m.names)),dtype=bool)
    for t in range(m.end):
        a=m.bar[t]
        level=np.where(m.star|(m.gem&(m.days[t]>="2020-08-24")),.215,.115)
        gap[t]=(a["op"]>0)&((np.abs(a["move"])>level)|(np.abs(a["gap"])>level))
    return gap


def prepare(m):
    known,paid=sources(m)
    review=Adjustments(m)
    assert not known[review.table.code].any()
    save(review.table,"reviewed_steps")
    gap=abnormal(m)
    np.save(OUT/"jumps.npy",gap)
    np.save(OUT/"meta.npy",known)
    coverage=pd.DataFrame(dict(symbol=m.names,metadata=known,action_applied=paid,irregular=gap.sum(0),
                since2011=gap[m.cut:].sum(0)))
    save(coverage,"action_scope")
    summary("accounting",dict(stocks=len(known),no_metadata=int((~known).sum()),no_applied_since2010=int((~paid).sum()),
        reviewed_actions=len(review.table),reviewed_symbols=review.table.symbol.nunique()))
    return known,paid,gap


def compute(q):
    m=q.m
    known,paid,gap=prepare(m)
    review=Adjustments(m)
    affected={}
    for a in review.table.itertuples():
        for date in range(a.ex-60,a.ex-1):
            affected.setdefault(date,[]).append(a)
    revised=np.full((m.end,4),np.nan)
    keys=list(dict.fromkeys(["mirror","inverse","climax_q","pool","climax","gap20",*locked().values()]))
    choices=q.ids(keys)
    kinds=["as_frozen","confirmed_step","metadata","applied","zero_unknown_gains",
           "zero_noaction_gains","zero_jump_gains","normal_path","all_alerts"]
    z=np.zeros((m.end,len(keys),4,len(kinds),8),dtype=float)
    z[:]=np.nan
    patches=[];examples=[]
    t0=time.monotonic()
    jumps=np.zeros((len(m.names),4),int)
    for k,h in enumerate(HORIZONS):jumps[:,k]=gap[1:1+h].sum(axis=0)
    for t in range(m.end-5):
        day=q.book.day(t)
        s=day["stock"]
        groups=q.many(t,choices)
        count=groups.sum(0)
        active=groups.any(1)
        g=groups[active].T.astype(float)
        cohort=s[active]
        available=known[s]
        any_action=paid[s]
        r=day["ratio"]
        val=np.isfinite(r)
        adj=r.copy()
        for event in affected.get(t,[]):
            col,ex,factor=event.code,event.ex,event.factor
            if col not in s:continue
            for k,h in enumerate(HORIZONS):
                if t+h>=ex and np.isfinite(r[s==col,k][0]):
                    j=np.flatnonzero(s==col)[0]
                    adj[j,k]/=factor
                    if groups[j,keys.index("climax_q")]:
                        patches.append(dict(date=m.days[t],symbol=m.names[col],ex_date=m.days[ex],h=h,entry=m.days[t+1],
                            end=m.days[t+h],first=float(net_short(r[j,k])),adjusted=float(net_short(adj[j,k]))))
        fixed=net_short(adj)
        revised[t]=np.nansum(fixed,axis=0)/np.maximum(1,val.sum(axis=0))
        valid_no_jump=jumps[s]==0
        nx=active & ~available
        nfix=active[:,None]&~valid_no_jump&val
        for j in np.flatnonzero(nfix[:,2]&groups[:,keys.index("climax_q")]):
            breaks=np.flatnonzero(gap[t+1:t+21,s[j]])
            examples.append(dict(date=m.days[t],symbol=m.names[s[j]],first=m.days[t+1+breaks[0]],
                                num=len(breaks),metadata=available[j],net=float(fixed[j,2])))
        if len(cohort):
            reference=net_short(r)
            full=[(val,reference),(val,fixed),(val&available[:,None],fixed),(val&any_action[:,None],fixed),
                 (val,np.where(available[:,None],fixed,np.minimum(fixed,0))),
                 (val,np.where(any_action[:,None],fixed,np.minimum(fixed,0))),
                 (val,np.where(valid_no_jump,fixed,np.minimum(fixed,0))),
                 (val&valid_no_jump,fixed),
                 (np.ones_like(val),np.nan_to_num(fixed))]
            for j,(allowed,result) in enumerate(full):
                # Row count does not use later prices to backfill a signal.
                f=allowed[active]
                net=np.where(f,result[active],0)
                win=net>1e-12
                gain=np.maximum(net,0.)
                a=g@f.astype(float)
                denom=np.where(a>0,a,np.nan)
                base=np.where(allowed,result,0).sum(0)/np.maximum(1,allowed.sum(0))
                base_win=((result>1.e-12)&allowed).sum(0)/np.maximum(1,allowed.sum(0))
                z[t,:,:,j,0]=a
                z[t,:,:,j,1]=g@net/denom
                z[t,:,:,j,2]=g@win.astype(float)/denom
                z[t,:,:,j,3]=g@gain/denom
                z[t,:,:,j,4]=g@(net< -1e-12).astype(float)/denom
                z[t,:,:,j,5]=g@((net>-.002+1e-12)&f).astype(float)/denom if j in range(4) or j==7 else np.nan
                z[t,:,:,j,6]=np.where(a>0,base,np.nan)
                z[t,:,:,j,7]=np.where(a>0,base_win,np.nan)
        for k,h in enumerate(HORIZONS):
            jumps[:,k]-=gap[t+1]
            if t+h+1<m.end:jumps[:,k]+=gap[t+h+1]
        if t%1500==0:print("action audit",m.days[t],round(time.monotonic()-t0,1),flush=True)
    np.save(OUT/"revised_market.npy",revised)
    save(pd.DataFrame(patches),"confirmed_repricing")
    save(pd.DataFrame(examples),"uncertain_jumps")
    rows=[]
    for period in SPANS:
        for k,h in enumerate(HORIZONS):
            for gate in ("daily","dual","inverse"):
                ix=q.times(period,h) if gate=="daily" else windows(q,period,h,gate)
                for j,key in enumerate(keys):
                    for n,kind in enumerate(kinds):
                        data=z[ix,j,k,n]
                        use=data[:,0]>0
                        if not use.any():continue
                        _,mean,win,gain,loss,down,base,bw=data[use].mean(0)
                        rows.append(dict(h=h,period=period,key=key,gate=gate,policy=kind,
                            n=data[use,0].sum(),dates=int(use.sum()),net=mean,win=win,down=down,
                            random=base,random_win=bw,alpha=mean-base,
                            payoff=(gain*loss/((gain-mean)*win)) if gain-mean>0 and win>0 else np.nan,
                            pf=gain/(gain-mean) if gain-mean>0 else np.nan))
    frame=pd.DataFrame(rows)
    save(frame,"quality")
    f=frame.query("key=='climax_q' and period=='full' and h==20 and gate=='daily'")
    print(f[["policy","dates","n","win","net","random","payoff","pf"]].round(5).to_string(index=False))


if __name__=="__main__":compute(Samples())
