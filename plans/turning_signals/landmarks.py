"""Hindsight reference turns. This module cannot emit trading signals."""
from turns import np,pd,OUT,Study,VALID,BLOCK,JUMP,ELIG,save,doc
import time

PAD=5
DEFS={"core":(20,.10,"open"),"daily":(20,.10,"range"),"near10":(10,.08,"open"),
      "near40":(40,.15,"open")}


def rolling(a,k,kind):
    # input [stocks,sessions]; result uses only the specified observations
    windows=np.lib.stride_tricks.sliding_window_view(a,k,axis=1)
    return getattr(windows,kind)(axis=-1)


def sums(a,k):
    c=np.cumsum(a,axis=1,dtype=np.int32)
    return c[:,k-1:]-np.pad(c[:,:-k],((0,0),(1,0)))


def pivots(basic,flags,low,high,side,w,limit):
    """Center date is a session, not its preceding signal date. Ties go to first."""
    live=(flags&VALID)>0
    n=live.shape[1]
    center=slice(w,n-w)
    price=low if side==1 else high
    usable=live[:,center]&basic[:,w-1:n-w-1]
    usable&=sums((flags&BLOCK)>0,2*w+1)==0
    count=sums(live,w)
    usable&=(count[:,:n-2*w]>=int(np.ceil(.9*w)))&(count[:,w+1:]>=int(np.ceil(.9*w)))
    clean=sums((flags&JUMP)>0,2*w+1)==0
    if side==1:
        local=rolling(np.where(live,price,np.inf),w,"min")
        far=rolling(np.where(live,high,-np.inf),w,"max")
        midpoint=price[:,center]
        extremum=(midpoint<local[:,:n-2*w]*(1-1.e-10))&(midpoint<=local[:,w+1:]*(1+1.e-10))
        swing=np.minimum(far[:,:n-2*w],far[:,w+1:])/np.where(usable,midpoint,1)-1.
    else:
        local=rolling(np.where(live,price,-np.inf),w,"max")
        far=rolling(np.where(live,low,np.inf),w,"min")
        midpoint=price[:,center]
        extremum=(midpoint>local[:,:n-2*w]*(1+1.e-10))&(midpoint>=local[:,w+1:]*(1-1.e-10))
        swing=1.-np.maximum(far[:,:n-2*w],far[:,w+1:])/np.where(usable,midpoint,1)
    s,j=np.where(usable&extremum&(swing>=limit-1e-10))
    return s,j+w,midpoint[s,j],swing[s,j],clean[s,j]


def build():
    q=Study();start=time.monotonic()
    ranges=np.load(OUT/"ranges.npy",mmap_mode="r")
    rows=[]
    for name,(w,limit,source) in DEFS.items():
        for begin in range(0,q.S,48):
            part=slice(begin,begin+48)
            bars=q.bars[part]
            basic=(q.f["mask"][part]&ELIG)>0
            if source=="range":
                low=ranges[part,:,0].astype(float)
                high=ranges[part,:,1].astype(float)
            else:low=high=bars["op"].copy()
            flags=bars["flag"].copy()
            for side in [1,-1]:
                s,t,v,swing,clean=pivots(basic,flags,low,high,side,w,limit)
                if len(t):
                    rows.append(pd.DataFrame(dict(definition=name,side=side,s=s+begin,t=t,
                         pivot=q.ids(s+begin,t),px=v,swing=swing,clean=clean)))
        print("reference",name,round(time.monotonic()-start,1),flush=True)
    frame=pd.concat(rows,ignore_index=True).sort_values(["definition","side","pivot"]).reset_index(drop=True)
    frame.to_parquet(OUT/"pivots.parquet",index=False)
    print(frame.groupby(["definition","side"]).size().to_string())


def load_pivots(q,period,side,kind="core"):
    lo,hi=q.span(period);w=DEFS[kind][0]
    d=pd.read_parquet(OUT/"pivots.parquet",filters=[("definition","==",kind),("side","==",side)])
    return d[(d.t>=lo+w+PAD+1)&(d.t<hi-w-PAD)].sort_values("pivot").reset_index(drop=True)


class Frame:
    """A flat map from signal times to a unique reference turn or -1."""
    def __init__(self,q,period,side,kind="core",radius=3,price=.03,timing="both",clean=False):
        self.q=q;self.side=side;self.period=period;self.kind=kind
        self.lo,self.hi=q.span(period)
        self.w=DEFS[kind][0]
        self.left=self.lo+self.w
        self.right=self.hi-self.w-1
        self.width=self.right-self.left
        self.targets=load_pivots(q,period,side,kind)
        if clean:
            m=q.stocks.metadata.to_numpy()
            self.targets=self.targets[self.targets.clean&m[self.targets.s]].reset_index(drop=True)
        self.n=len(self.targets)
        piv=self.targets["pivot"].to_numpy(dtype="i4")
        self.piv=piv
        assert (np.diff(piv)>2*radius).all() or (np.diff(piv)[np.diff(piv//q.T)==0]>2*radius).all()
        offsets=np.arange(-radius,radius+1,dtype=np.int32)
        if timing=="before":offsets=offsets[offsets<=0]
        if timing=="after":offsets=offsets[offsets>=0]
        candidates=piv[:,None]+offsets
        ok=(q.f["mask"].reshape(-1)[candidates-1]&ELIG)>0
        ok&=q.traded(candidates-1,side)
        x=q.flat["op"][candidates]
        cost=side*(x/self.targets.px.to_numpy()[:,None]-1.)
        ok&=(cost<=price+1.e-9)&(cost>=-1.e-6)
        self.gaps=np.where(ok,cost,np.nan)
        self.pos,self.cidx=np.where(ok)
        self.candidates=candidates[self.pos,self.cidx]-1
        self.reachable=int(ok.any(1).sum())
        self.offsets=offsets
        self.index=np.full(q.S*self.width,-1,dtype="i4")
        self.index[self.local(self.candidates)]=self.pos

    def local(self,idx):
        return (idx//self.q.T)*self.width+idx%self.q.T-self.left

    def subset(self,z):
        dates=z%self.q.T
        return z[(dates>=self.left)&(dates<self.right)]

    def match(self,z):
        return self.index[self.local(z)]

    def score(self,active):
        z=self.subset(active)
        p=self.match(z)
        ok=p>=0
        labels=p[ok]
        if len(labels):assert (np.diff(labels)>=0).all()
        hits=int(len(labels)>0)+int((np.diff(labels)>0).sum())
        close_at=self.q.flat["op"][z[ok]+1]
        reference=self.targets.px.to_numpy()[labels]
        gap=self.side*(close_at/reference-1.)
        return dict(n=len(z),targets=self.n,reachable=self.reachable,hits=hits,touches=int(ok.sum()),
             recall=hits/max(1,self.n),yield100=hits/max(1,len(z)),precision=ok.mean() if len(z) else np.nan,
             f1=2*hits/max(1,self.n+len(z)),median_gap=np.median(gap) if len(gap) else np.nan)


if __name__=="__main__":build()
