"""Independent first alert + up to two more while the original episode is active."""
from turns import *
from pairing import bounds,combined,load_sets
from itertools import product

LENGTH=20
RULES=["step","record","fresh20","recover","turn","fast"]
LABELS={"step":"继续偏离","record":"观察段再创新极值","fresh20":"收盘创20日新极值",
        "recover":"从更差位置收回","turn":"在更差位置收出反向K线","fast":"再单日同向走出3%"}


def episode_starts(z,d,T,length=LENGTH):
    """The next opposite only terminates an episode; it cannot select an earlier alert."""
    starts,ends=[],[]
    for j,t in enumerate(z.tolist()):
        if not starts or t//T!=previous or t>=ends[-1] or d[j]!=side:
            if starts and t//T==previous and d[j]!=side:ends[-1]=min(ends[-1],t)
            previous=t//T;side=d[j];starts.append(j)
            ends.append(min(t+length,(previous+1)*T))
    return np.asarray(starts,dtype=int),np.asarray(ends,dtype="i4")


def plans():
    for rule,gap,step in product(RULES,(1,2,3),(0,3,5)):
        yield dict(rule=rule,gap=gap,step=step)


class Episodes:
    def __init__(self,q,side,period):
        lo,hi=q.span(period)
        self.q=q;self.side=side;self.period=period
        z,d=combined(q.restrict(q.signal(1),period),q.restrict(q.signal(-1),period))
        i,end=episode_starts(z,d,q.T)
        take=d[i]==side
        self.start=z[i[take]]
        self.end=end[take]
        dates=self.start[:,None]+np.arange(LENGTH,dtype="i4")
        self.valid=(dates<self.end[:,None])&(dates%q.T<hi)
        self.ids=np.where(self.valid,dates,self.start[:,None])
        x=q.flat[self.ids];feat=q.f.reshape(-1)[self.ids]
        self.legacy=((x["signal"]&(LONG if side==1 else SHORT))!=0)&self.valid
        assert self.legacy[:,0].all() and np.array_equal(self.ids[self.legacy],z[d==side])
        self.eligible=((feat["mask"]&ELIG)!=0)&self.valid
        self.permit=self.eligible&(feat["d"]*side<0)
        self.c=x["cl"].copy()
        self.turn=(feat["mask"]&(POS if side==1 else NEG))!=0
        self.recover=feat["move"]*side>0
        self.burst=-feat["move"]*side>=.03
        signed=np.where(((x["flag"]&VALID)!=0)&self.valid,self.c*side,np.inf)
        self.record=np.c_[np.zeros(len(x),bool),signed[:,1:]<np.minimum.accumulate(signed,axis=1)[:,:-1]]
        # The list of new 20-day closes is independent of the EMA/ATR magnitude.
        lookback=np.full(len(self.start),np.inf)
        for lag in range(1,21):
            idx=self.start-lag
            tail=q.flat[np.maximum(idx,0)]
            use=(self.start%q.T>=lag)&((tail["flag"]&VALID)!=0)
            lookback=np.minimum(lookback,np.where(use,tail["cl"]*side,np.inf))
        # Rolling 20-session extreme at each observed close.
        past=self.start[:,None]+np.arange(-20,LENGTH,dtype="i4")
        ok=past>=self.start[:,None]//q.T*q.T
        quote=q.flat[np.where(ok& (past<(self.start[:,None]//q.T+1)*q.T),past,self.start[:,None])]
        values=np.where(ok&((quote["flag"]&VALID)!=0),quote["cl"]*side,np.inf)
        ref=np.lib.stride_tricks.sliding_window_view(values,20,axis=1)[:,:-1].min(axis=2)
        assert np.allclose(lookback,ref[:,0])
        self.fresh=signed<ref
        self.gates=dict(step=self.permit,record=self.permit&self.record,
                fresh20=self.permit&self.fresh,recover=self.permit&self.recover,
                turn=self.permit&self.turn,fast=self.permit&self.burst)

    def emit(self,rule,gap,step,keep=True):
        """Reset the comparison price only on an alert, never on an unreported extreme."""
        out=self.legacy.copy() if keep else np.zeros_like(self.legacy)
        out[:,0]=True
        extras=np.zeros(len(out),dtype="i1")
        prev=np.zeros(len(out),dtype="i1");ref=self.c[:,0].copy()
        gate=self.gates[rule]
        for t in range(1,LENGTH):
            current=self.c[:,t]
            advance=self.side*(ref-current)
            condition=advance>=ref*(step/100)-1e-10 if step else advance>1e-10
            added=(~out[:,t])&gate[:,t]&(t-prev>=gap)&(extras<2)&condition
            extras+=added;out[:,t]|=added
            ref=np.where(out[:,t],current,ref)
            prev[out[:,t]]=t
        assert (out<=self.valid).all()
        return out


def build_signals(q,lock):
    out={}
    for side in [1,-1]:
        choice=lock[SIDES[side]]
        lists={k:[] for k in ("plus","cap3","extra")}
        for period in ("old","full"):
            e=Episodes(q,side,period)
            plan=choice["plan"]
            use=e.emit(**plan) if plan else e.legacy
            capped=e.emit(**plan,keep=False) if plan else e.legacy&(np.cumsum(e.legacy,axis=1)<=3)
            lists["plus"].append(e.ids[use])
            lists["cap3"].append(e.ids[capped])
            lists["extra"].append(e.ids[use&~e.legacy])
        for k,a in lists.items():
            z=np.sort(np.concatenate(a))
            assert np.all(np.diff(z)>0)
            out[SIDES[side]+"_"+k]=z
        assert np.array_equal(np.union1d(q.signal(side),out[SIDES[side]+"_extra"]),out[SIDES[side]+"_plus"])
    np.savez(OUT/"repeat.npz",**out)


def load_more():
    with np.load(OUT/"repeat.npz") as a:
        return {k:(a["buy_"+k],a["sell_"+k]) for k in ("plus","cap3","extra")}
