"""Cache the outcome *conditional on entry*. Admission uses only the current flag and prior position."""
from increment_data import *
from realtime import History,LONG,SHORT,CAPPED,STRESS
from pair_engine import close_leg,intention,entry_flag,Policy


def available_from(path,opposite,stop,style,hi):
    if stop>=hi:return hi
    if style=="open":
        i=np.searchsorted(opposite,stop-1)
        if i<len(opposite) and opposite[i]==stop-1:return stop-1
    return stop


def compute(q,x,period,policy=CAPPED,write=True):
    lo,hi=q.span(period)
    ranges=np.load(TURNS/"ranges.npy",mmap_mode="r")
    rows=[];bad=[]
    scope=(x.t>=lo)&(x.t<hi)
    for s in range(q.S):
        start,end=x.cuts[s:s+2]
        ids=np.flatnonzero(scope[start:end])+start
        if not len(ids):continue
        path=History(q.bars[s])
        buy=x.t[ids[x.d[ids]==1]].astype(int)
        sell=x.t[ids[x.d[ids]==-1]].astype(int)
        for i in ids.tolist():
            t=int(x.t[i]);side=int(x.d[i]);entry=t+1
            own,opp=(buy,sell) if side==1 else (sell,buy)
            reason=None
            if entry>=hi:reason="pending"
            elif not (path.flags[entry]&entry_flag(side,policy.strict)):reason="unfilled"
            if reason:
                bad.append((i,s,t,side,reason));continue
            due,at_close,why,first=intention(opp,own,entry,hi,policy,side)
            stop,mark,status,style,ratio,net,days,stuck,wait,stale,jump=close_leg(
                 path,entry,side,hi,due,at_close,why,first,policy.strict)
            nxt=available_from(path,opp,stop,style,hi)
            assert nxt>t
            worst=np.nan;best=np.nan
            if np.isfinite(net):
                right=mark+int(style!="open")
                quote=ranges[s,entry:right]
                ok=(path.flags[entry:right]&VALID)!=0
                if ok.any():
                    low=float(quote[ok,0].min())/path.o[entry]
                    high=float(quote[ok,1].max())/path.o[entry]
                    worst=min(net,profit(side,low if side==1 else high))
                    best=max(net,profit(side,high if side==1 else low))
                else:worst=best=net
            rows.append((i,s,t,side,entry,stop,mark,nxt,why,first,status,style,
                    ratio,net,days,stuck,wait,stale,jump,worst,best))
    legs=pd.DataFrame(rows,columns=("id s signal side entry stop mark next_t reason opposite status style "
              "ratio net days stuck wait stale jump worst best").split())
    for field in "id s signal side entry stop mark next_t opposite days stuck wait stale jump".split():
        legs[field]=legs[field].astype("i4")
    if write:
        legs.to_parquet(OUT/("offers_"+period+".parquet"),index=False)
        pd.DataFrame(bad,columns="id s signal side reason".split()).to_parquet(
            OUT/("fail_"+period+".parquet"),index=False)
    return legs


def engine(legs,allowed,q):
    """One position per stock for each column. An early reversal always uses the raw opposite clock."""
    assert len(legs)==len(allowed)
    assert allowed.dtype==bool
    now=legs.s.to_numpy()*q.T+legs.signal.to_numpy()
    next_t=legs.s.to_numpy()*q.T+legs.next_t.to_numpy()
    assert (np.diff(now)>0).all() and (next_t>now).all()
    cursor=np.full(allowed.shape[1],-1,dtype="i4")
    selected=np.empty_like(allowed)
    for i,(t,end) in enumerate(zip(now.tolist(),next_t.tolist())):
        active=selected[i]
        np.less_equal(cursor,t,out=active)
        active&=allowed[i]
        np.copyto(cursor,end,where=active)
    return selected


def load_legs(period):
    return pd.read_parquet(OUT/("offers_"+period+".parquet"))


def unfiltered(legs,q):
    return engine(legs,np.ones((len(legs),1),bool),q)[:,0]


def main():
    q,x=inputs()
    old=pd.read_csv(TURNS/"online.csv",encoding="utf-8-sig").query("method=='limits' and rule=='balanced' and scope=='priced'")
    for p in ["test","early","middle","late","full","old"]:
        legs=compute(q,x,p)
        actual=legs[unfiltered(legs,q)]
        if p in ("full","test"):
            ref=pd.read_parquet(TURNS/("live_"+p+"_balanced_limits.parquet"))
            for col in ("s","side","signal","entry","stop","mark","status","style","net"):
                np.testing.assert_array_equal(ref[col].to_numpy(),actual[col].to_numpy())
        for side in SIDES:
            a=actual[actual.net.notna()&(actual.side==side)]
            b=old[(old.side==side)&(old.period==p)].iloc[0]
            assert len(a)==b.n and abs(a.net.mean()-b.net)<1.e-11
        print(p,len(legs),len(actual),actual.reason.value_counts().to_dict(),flush=True)


if __name__=="__main__":main()
