"""Evaluate independent daily screens. Store matched sufficient statistics by day, never per trade portfolios."""
from core import data, OUT, np, pd, HORIZONS, SPANS, save, summary, csv, inverse_cache, net_short, dates
from screens import build, gates, PRIMARY, RECIP
from outcomes import Book
import time

FIELDS="n net win fall profit loss risk10 big10 peer peer_win raw".split()
C={x:i for i,x in enumerate(FIELDS)}


def features(q,bins):
    ok=np.isfinite(q)
    r=np.where(ok,net_short(q),0.)
    win=(r>1.e-12)
    loss=(r< -1.e-12)
    fall=q<1.-1.e-12
    mean=np.zeros_like(q)
    state=np.zeros_like(q)
    for k in range(q.shape[1]):
        cnt=np.maximum(1,np.bincount(bins,weights=ok[:,k],minlength=45))
        for arr,dest in [(r,mean),(win,state)]:
            sums=np.bincount(bins,weights=arr[:,k],minlength=45)
            dest[:,k]=(sums/cnt)[bins]*ok[:,k]
    return np.stack([ok,r,win,fall,r*win,loss,r<=-.1,r>=.1,mean,state,np.where(ok,1.-q,0.)],axis=-1)


def make():
    m=data()
    b=Book(m)
    inv=inverse_cache(m)
    definitions=build(m,0,inv,definitions=True)
    keys=definitions.key.tolist()
    assert keys[0]=="valid" and len(keys)==len(set(keys))
    save(definitions,"definitions")
    counts=np.zeros((m.end,len(keys)),dtype="<i4")
    membership=np.lib.format.open_memmap(OUT/"membership.npy",mode="w+",dtype="u1",
                                        shape=(len(b.obs),(len(keys)+7)//8))
    stats=np.lib.format.open_memmap(OUT/"sums.npy",mode="w+",dtype="<f8",
                                     shape=(m.end,len(keys),4,len(FIELDS)))
    rows=[]
    start=time.monotonic()
    for t in range(m.end):
        day=b.day(t)
        ids=day["stock"]
        rec,sets=build(m,t,inv,ids)
        assert list(sets)==keys
        assert rec["n"]==len(day)
        rows.append(dict(t=t,date=m.days[t],**rec))
        binary=np.stack(list(sets.values()))
        membership[b.edges[t]:b.edges[t+1]]=np.packbits(binary.T,axis=1,bitorder="little")
        flags=np.ascontiguousarray(binary,dtype="f8")
        counts[t]=flags.sum(axis=1)
        # Ex-post data only enter after the entire daily membership matrix is fixed.
        f=features(day["ratio"],day["bin"])
        stats[t]=(flags@f.reshape(len(ids),-1)).reshape(len(keys),4,len(FIELDS))
        if t%400==0:print("daily",t,m.days[t],len(keys),round(time.monotonic()-start,1),flush=True)
    stats.flush()
    membership.flush()
    np.save(OUT/"counts.npy",counts)
    save(pd.DataFrame(rows),"calendar")
    summary("matrix",dict(keys=keys,fields=FIELDS,shape=list(stats.shape)))
    print("complete",stats.shape,int(counts[:,0].sum()))


def safe_div(a,b):
    return np.divide(a,b,out=np.full_like(a,np.nan,dtype="f8"),where=np.asarray(b)>0)


def reduce_events(values,baseline,names,selected,days,years,per_signal=False):
    """Rows are dates x rules x fields. Baseline is the same-date market, not independent draws."""
    n=values[:,:,C["n"]]
    have=n>0
    wt=n if per_signal else have.astype(float)
    total=wt.sum(0)
    denominator=np.where(have,n,1.)
    def avg(x):return safe_div((x*wt).sum(0),total)
    def series(key):return values[:,:,C[key]]/denominator
    def same(key):
        ref=baseline[:,C[key]]/np.maximum(1.,baseline[:,C["n"]])
        return np.broadcast_to(ref[:,None],n.shape)
    def mean(key):return avg(series(key))
    net=series("net")
    alpha=net-same("net")
    win=mean("win")
    loss=mean("loss")
    positive=mean("profit")
    negative=positive-mean("net")
    active_years=np.unique(years)
    pos_yrs=np.zeros(n.shape[1],dtype=int)
    pos_peer=pos_yrs.copy()
    plus_yrs=pos_yrs.copy()
    seen=pos_yrs.copy()
    for yr in active_years:
        sub=(years==yr)
        seen+=have[sub].any(0)
        pos_yrs+=(net[sub]*wt[sub]).sum(0)>1e-10
        plus_yrs+=(alpha[sub]*wt[sub]).sum(0)>1e-10
        pos_peer+=((net[sub]-series("peer")[sub])*wt[sub]).sum(0)>1e-10
    dc=have.sum(0)
    selected_n=selected.sum(0)
    none=np.zeros(n.shape[1])
    return pd.DataFrame(dict(key=names,obs=n.sum(0).round().astype(int),selected=selected_n,dates=dc,
        active_days=(selected>0).sum(0),coverage=safe_div(n.sum(0),selected_n),
        net=mean("net"),gross=mean("raw"),win=win,down=mean("fall"),
        random=avg(same("net")),random_win=avg(same("win")),random_down=avg(same("fall")),
        alpha=avg(alpha),adv_win=win-avg(same("win")),peer=mean("peer"),peer_win=mean("peer_win"),
        style=mean("net")-mean("peer"),mean_gain=safe_div(positive,win),
        mean_loss=safe_div(negative,loss),payoff=safe_div(positive*loss,win*negative),
        pf=safe_div(positive,negative),loss10=mean("risk10"),gain10=mean("big10"),
        beat=avg(alpha>1e-10),profit_dates=avg(net>1e-10),
        years=seen,net_years=pos_yrs,beat_years=plus_yrs,style_years=pos_peer,
        max_day=np.where(dc>0,np.max(np.where(have,net,-np.inf),axis=0),np.nan),
        min_day=np.where(dc>0,np.min(np.where(have,net,np.inf),axis=0),np.nan),
        ex_best=safe_div((net*have).sum(0)-np.max(np.where(have,net,-np.inf),axis=0),dc-1)))


class Matrix:
    def __init__(self,revised=False):
        self.m=data()
        self.cal=csv("calendar")
        self.years=self.m.dates.year.to_numpy()
        self.defs=csv("definitions")
        self.keys=self.defs.key.tolist()
        self.ix={k:i for i,k in enumerate(self.keys)}
        self.counts=np.load(OUT/"counts.npy",mmap_mode="r")
        self.x=np.load(OUT/"sums.npy",mmap_mode="c" if revised else "r")
        if revised:
            with np.load(OUT/"reviewed_delta.npz") as patches:
                self.x[patches["days"]]=patches["updated"]
        self.gates=gates(self.cal)
        assert self.x.shape==(self.m.end,len(self.keys),4,len(FIELDS))
        assert np.array_equal(self.cal.date,self.m.days)
    def times(self,period,h):
        l,r=dates(self.m,period)
        return np.arange(l,r-h)
    def ids(self,keys):
        return np.array([self.ix[q] for q in keys])
    def calc(self,t,h,keys=None,by="date"):
        if not len(t):return pd.DataFrame()
        k=HORIZONS.index(h)
        if keys is None:keys=self.keys
        cols=self.ids(keys)
        v=self.x[t[:,None],cols[None,:],k,:]
        n=self.counts[t[:,None],cols[None,:]]
        return reduce_events(v,self.x[t,0,k,:],keys,n,t,self.years[t],by=="stock")
    def all_rules(self,spans):
        rows=[]
        for p in spans:
            for h in HORIZONS:
                t=self.times(p,h)
                for by in ("date","stock"):
                    a=self.calc(t,h,by=by)
                    rows.append(a.assign(period=p,h=h,weight=by))
        return pd.concat(rows,ignore_index=True).merge(self.defs,how="left",on="key",validate="many_to_one")


if __name__=="__main__":make()
