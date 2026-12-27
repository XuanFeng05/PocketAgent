"""Forward prices on a full-market tape, independent of any particular screen."""
from core import OUT, np, pd, data, save, summary, group_bins, HORIZONS
import time

# Status flags. A plain price forecast uses PAIR. Execution diagnostics apply other fields separately.
PAIR, NO_OPEN, QUARANTINE, DOWN_OPEN, UP_END, BELOW_REF, STRESS_FLOOR, NO_END = [1<<i for i in range(8)]
OUTCOME=np.dtype([("stock","<u2"),("bin","u1"),("status","u1",4),("ratio","<f8",4),
                  ("last","<f4",4)])


def price_limits(m,t,ids):
    q=m.bar[t,ids]
    width=np.where(m.star[ids]|(m.gem[ids] & (m.days[t]>="2020-08-24")),.20,.10)
    previous=q["op"]/(1.+q["gap"])
    def bound(r):
        return np.floor(previous*(1.+r)*100+.5000001)/100
    return bound(-width),bound(width),bound(-.05),bound(0.)


def build():
    m=data()
    OUT.mkdir(parents=True,exist_ok=True)
    cal=pd.read_csv(OUT.parent/"breadth_entries_20261127/calendar.csv")
    assert np.array_equal(cal.date,m.days)
    offsets=np.r_[0,cal.n.cumsum().to_numpy()]
    z=np.lib.format.open_memmap(OUT/"outcomes.npy",mode="w+",dtype=OUTCOME,shape=(int(offsets[-1]),))
    all_ids=np.arange(len(m.names))
    t0=time.monotonic()
    future={}
    def next_day(i):
        """Save 60 forward sessions densely once, then reuse each day across horizons."""
        a=m.bar[i]
        lo,hi,tight,ref=price_limits(m,i,all_ids)
        flags=(np.where(a["op"]>0,0,NO_OPEN) |
               np.where(a["op"]<=lo+1e-7,DOWN_OPEN,0) |
               np.where(a["op"]<ref-1e-7,BELOW_REF,0) |
               np.where(a["op"]<=tight+1e-7,STRESS_FLOOR,0)).astype("u1")
        upper=np.where((a["px"]>0)&(a["px"]>=hi-1.e-7),UP_END,0).astype("u1")
        return a["o"].copy(),a["c"].copy(),a["blocked"].copy(),flags,upper
    for j in range(1,61):future[j]=next_day(j)
    for t in range(m.end):
        a=m.bar[t]
        ids=np.flatnonzero(a["valid"]>0)
        group=z[offsets[t]:offsets[t+1]]
        assert len(ids)==len(group)
        group["stock"]=ids
        group["bin"]=group_bins(m,a)[ids]
        group["ratio"]=np.nan
        group["last"]=np.nan
        group["status"]=NO_OPEN|NO_END
        if t+1>=m.end:break
        op=future[t+1][0]
        flags=future[t+1][3]
        last=op.copy()
        isolated=np.zeros(len(op),dtype=bool)
        for j in range(1, min(60,m.end-1-t)+1):
            _,close,bad,_,upper=future[t+j]
            isolated|=bad>0
            np.copyto(last,close,where=close>0)
            if j not in HORIZONS:continue
            k=HORIZONS.index(j)
            live=(op>0)&~isolated
            use=live&(close>0)
            status=flags|upper|np.where(isolated,QUARANTINE,0).astype("u1")
            status|=np.where(close<=0,NO_END,0).astype("u1")
            status|=use.astype("u1")
            group["status"][:,k]=status[ids]
            group["ratio"][:,k]=np.divide(close,op,out=np.full_like(op,np.nan),where=use)[ids]
            group["last"][:,k]=np.divide(last,op,out=np.full_like(op,np.nan),where=live)[ids]
        del future[t+1]
        if t+61<m.end:future[t+61]=next_day(t+61)
        if t%1000==0:print(m.days[t],int(offsets[t]),round(time.monotonic()-t0,1),flush=True)
    z.flush()
    assert np.load(OUT/"outcomes.npy",mmap_mode="r").shape==z.shape
    np.save(OUT/"offsets.npy",offsets)
    summary("outcome_info",dict(days=m.end,stocks=len(m.names),n=int(offsets[-1]),end=m.days[-1]))
    print("standalone observations",int(offsets[-1]),flush=True)


class Book:
    def __init__(self,m,revised=False):
        self.m=m
        self.edges=np.load(OUT/"offsets.npy")
        self.obs=np.load(OUT/"outcomes.npy",mmap_mode="r")
        assert self.obs.dtype==OUTCOME and self.edges[-1]==len(self.obs) and len(self.edges)==m.end+1
        self.changes={}
        if revised:
            from reviewed_actions import Adjustments
            for e in Adjustments(m).table.itertuples():
                for t in range(e.ex-60,e.ex-1):
                    self.changes.setdefault(t,[]).append(e)
    def day(self,t):
        d=self.obs[self.edges[t]:self.edges[t+1]]
        if t not in self.changes:return d
        d=d.copy()
        for e in self.changes[t]:
            j=np.searchsorted(d["stock"],e.code)
            if j==len(d) or d["stock"][j]!=e.code:continue
            for k,h in enumerate(HORIZONS):
                if t+h<e.ex:continue
                d["ratio"][j,k]/=e.factor
                # A missing endpoint can precede the first ex-date print only if
                # the distribution itself was not observed. Each reviewed date
                # here has a positive raw and adjusted quote, verified on load.
                d["last"][j,k]/=e.factor
        return d


if __name__=="__main__":build()
