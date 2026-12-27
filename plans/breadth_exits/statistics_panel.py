"""Paired market-window uncertainty, including simultaneous family sign-flip diagnostic."""
from tape import np,pd,OUT
from evaluate import Ledger
from extra import Extra
from rules import LOOKUP
from inference import rademacher


def cluster(df,events,sample,phase):
    # Rows in x must refer to the same market clocks for every compared rule.
    returns=df.pivot(index="event",columns="rule",values="ret")
    risk=df.pivot(index="event",columns="rule",values="dd")
    win=df.pivot(index="event",columns="rule",values="win")
    if not (returns.notna().all().all() and risk.notna().all().all()):
        raise ValueError("missing matched observation")
    when=events.set_index("event").loc[returns.index,"date"]
    yrs=pd.to_datetime(when).dt.year
    seasons=np.arange(yrs.min(),yrs.max()+1)
    size=len(seasons)
    counts=np.array([(yrs==y).sum() for y in seasons])
    pieces=[returns,risk,win]
    diffs=[x.sub(x["hold20"],axis=0) for x in pieces]
    total=np.concatenate([x.groupby(yrs).sum().reindex(seasons,fill_value=0).to_numpy() for x in diffs],axis=1)
    # Year-based paired sign flips and joint max-T correction for the 2 primary outcomes.
    L=len(returns.columns)
    p,adj=rademacher(total[:,:2*L])
    keep=np.flatnonzero(counts>0)
    n_draws=30000
    rng=np.random.default_rng(240717+size)
    idx=rng.integers(size,size=(n_draws,(size+1)//2))
    years=np.stack([idx,(idx+1)%size],axis=2).reshape(n_draws,-1)[:,:size]
    w=np.zeros((n_draws,size),dtype="f8")
    for k in range(size):w[np.arange(n_draws),years[:,k]]+=1
    denom=w@counts
    w=w[denom>0]/denom[denom>0,None]
    low=[];high=[]
    # Batch projections to bound working set.
    for j in range(0,total.shape[1],64):
        a=w@total[:,j:j+64]
        v=np.quantile(a,[.025,.975],axis=0)
        low.extend(v[0]);high.extend(v[1])
    vals=[x.to_numpy() for x in diffs]
    n=len(returns)
    rows=[]
    for k,name in enumerate(returns.columns):
        if name=="hold20":continue
        a=vals[0][:,k];b=vals[1][:,k];c=vals[2][:,k]
        jack=(total[:,k].sum()-total[keep,k])/(n-counts[keep])
        hit=(np.abs(a)>1e-8)|(np.abs(b)>1e-8)
        rows.append(dict(period=sample,phase=phase,rule=name,windows=n,changed=int(hit.sum()),
           return_delta=a.mean(),return_lo=low[k],return_hi=high[k],p_return=p[k],adjusted_return=adj[k],
           dd_delta=b.mean(),dd_lo=low[L+k],dd_hi=high[L+k],p_dd=p[L+k],adjusted_dd=adj[L+k],
           win_delta=c.mean(),win_lo=low[2*L+k],win_hi=high[2*L+k],
           best_removed=(a.sum()-a.max())/(n-1),both=int(((a>1e-8)&(b< -1e-8)).sum()),
           min_jack=jack.min(),max_jack=jack.max(),years_helped=int((total[:,k]>1e-8).sum()),
           years_changed=int((np.abs(total[:,k])>1e-8).sum()),years=len(keep)))
    return pd.DataFrame(rows)


def main():
    s=Ledger()
    e=Extra(s)
    LOOKUP.update({r.key:r for r,_,_,_ in e.specs})
    core=pd.read_parquet(OUT/"windows.parquet")
    extra=pd.read_parquet(OUT/"extra_windows.parquet")
    cap=pd.read_parquet(OUT/"cap_events.parquet")
    # Extended-cap columns are calibrated against one common 20-session reference.
    cap=cap[~((cap.rule!="hold20")&(cap.cap==20))].copy()
    cap["rule"]=np.where((cap.rule=="hold20")&(cap.cap==20),"hold20",
                         cap.rule+"@"+cap.cap.astype(str))
    tests={"first":core,"follow":extra,"symmetry":pd.read_parquet(OUT/"symmetry_windows.parquet"),"long":cap}
    rows=[]
    for phase,x in tests.items():
        for period in ["full","old","recent","early","late"]:
            ids=s.events[s.events["is_"+period]].event
            a=x[(x.order=="low_first")&x.event.isin(ids)]
            rows.append(cluster(a,s.events,period,phase))
        print(phase,flush=True)
    ans=pd.concat(rows,ignore_index=True)
    ans.to_csv(OUT/"paired_inference.csv",index=False,encoding="utf-8-sig")
    print(ans.query("period=='full' and rule in ['fast1_10','hold20','tpA6','tp10','tp15@40','box15_10','userATR']")[
        ["rule","changed","return_delta","return_lo","return_hi","dd_delta","dd_lo","dd_hi","adjusted_return"]].round(6))


if __name__=="__main__":main()
