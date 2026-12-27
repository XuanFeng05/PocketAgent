"""Stock cooldown and executable-direction stress tests. Never reuse a buy or holding."""
from core import np,pd,OUT,save,HORIZONS,SPANS,dates,net_short,FEE
from matrix import Matrix,features,C
from study import sample_keys,locked,windows
from outcomes import Book,PAIR,NO_OPEN,QUARANTINE,DOWN_OPEN,UP_END,BELOW_REF,STRESS_FLOOR,NO_END
import time


class Samples(Matrix):
    def __init__(self,revised=False):
        super().__init__(revised=revised)
        self.book=Book(self.m,revised=revised)
        self.mask=np.load(OUT/"membership.npy",mmap_mode="r")
        assert len(self.mask)==len(self.book.obs)
    def raw(self,t):
        start,end=self.book.edges[t:t+2]
        return self.mask[start:end]
    def pick(self,t,key):
        j=self.ix[key]
        return (self.raw(t)[:,j//8] & (1<<(j%8)))!=0
    def many(self,t,cols):
        xx=self.raw(t)
        return (xx[:,cols//8] & (1<<(cols%8)))!=0


NAMES=("signals","n","net","win","down","random","random_win","peer","fee30","fee50",
    "gap_ok","gap_net","gap_ref","regular","regular_net","regular_ref","regular_win",
    "strict","strict_net","eligible0","eligible_net","eligible_ref",
    "available","carry_sum","unknown","no_open","no_end","blocked","open_down","cover_up",
    "loss10","loss20","gain10","gain20","timing_days","nominal_net")
IDX={k:i for i,k in enumerate(NAMES)}


def diagnostics(day):
    st,q=day["status"],day["ratio"]
    use=(st&PAIR)>0
    no=(st&NO_OPEN)>0
    bad=((st&QUARANTINE)>0)&~no
    unusable=((st&NO_END)>0)&~no&~bad
    down=((st&DOWN_OPEN)>0)&~no
    up=((st&UP_END)>0)&use
    regular=use&~down&~up
    strict=regular&((st&STRESS_FLOOR)==0)
    gap=use&((st&BELOW_REF)==0)
    eligible=regular&gap
    last=day["last"].astype("f8")
    avail=np.isfinite(last)&~down
    unknown=bad&~down
    y=np.where(use,net_short(q),0.)
    carry=np.where(avail,net_short(last),0.)
    yes=y>1e-12
    market=np.sum(y,axis=0)/np.maximum(use.sum(axis=0),1)
    win=np.sum(yes,axis=0)/np.maximum(use.sum(axis=0),1)
    def match(k):return k*((y*k).sum(axis=0)/np.maximum(k.sum(axis=0),1))
    base=features(q,day["bin"])[:,:,C["peer"]]
    # All monetary totals are in units of the opening notional. Unpriced quarantines
    # do not count as free profits on a fictional fall to zero.
    return np.stack([np.ones_like(q),use,y,yes,q<1.-1.e-12,market*use,win*use,base,
        np.where(use,net_short(q,.003),0.),np.where(use,net_short(q,.005),0.),
        gap,gap*y,match(gap),regular,regular*y,match(regular),regular*yes,
        strict,strict*y,eligible,eligible*y,match(eligible),avail,carry,unknown,no,unusable,
        bad,down,up,y<=-.1,y<=-.2,y>=.1,y>=.2,use*np.array(HORIZONS),y],axis=-1)


def collapse(x):
    # x dimensions: time x rules x fields
    d={k:x[:,:,j] for j,k in enumerate(NAMES)}
    sums={k:np.round(v.sum(0)).astype(int) for k,v in d.items() if k in
          "signals n no_open no_end blocked open_down cover_up regular eligible0 unknown available strict".split()}
    def avg(key,den="n"):
        a=d[key] if isinstance(key,str) else key
        div=d[den]
        count=np.sum(div>0,axis=0)
        total=np.sum(a/np.maximum(1,div),axis=0)
        return np.divide(total,count,out=np.full_like(total,np.nan),where=count>0)
    def pool(key):
        return np.divide(d[key].sum(0),sums["n"],out=np.full(d[key].shape[1],np.nan),where=sums["n"]>0)
    return pd.DataFrame(dict(**sums,dates=(d["n"]>0).sum(0),
        net=avg("net"),win=avg("win"),down=avg("down"),random=avg("random"),random_win=avg("random_win"),
        peer=avg("peer"),pooled=pool("net"),pooled_win=pool("win"),pooled_random=pool("random"),
        fee30=avg("fee30"),fee50=avg("fee50"),regular_net=avg("regular_net","regular"),
        regular_ref=avg("regular_ref","regular"),regular_win=avg("regular_win","regular"),
        gap_net=avg("gap_net","gap_ok"),gap_ref=avg("gap_ref","gap_ok"),
        eligible_net=avg("eligible_net","eligible0"),eligible_ref=avg("eligible_ref","eligible0"),
        strict_net=avg("strict_net","strict"),carry=avg("carry_sum","signals"),
        hostile=avg(d["carry_sum"]-d["unknown"],"signals"),
        finance6=avg(d["net"]-d["timing_days"]*.06/250),
        loss10=avg("loss10"),loss20=avg("loss20"),gain10=avg("gain10"),gain20=avg("gain20")))


def evaluate(q,keys):
    m=q.m
    cols=q.ids(keys)
    n=len(keys)
    path=np.zeros((2,m.end,n,4,len(NAMES)),dtype="f8")
    wait=np.zeros((len(m.names),n,4),dtype=np.int32)
    start=time.monotonic()
    for t in range(m.end-5):
        if t==m.cut:wait[:]=0
        day=q.book.day(t)
        ids=day["stock"]
        member=q.many(t,cols)
        ready=wait[ids]<=t
        hit=member[:,:,None]&ready
        wait[ids]=np.where(hit,t+np.array(HORIZONS)[None,None,:],wait[ids])
        # Statistics are evaluated only after both versions of the signal have been decided.
        fields=diagnostics(day)
        path[0,t]=(member.T.astype(float)@fields.reshape(len(day),-1)).reshape(n,4,len(NAMES))
        for k,h in enumerate(HORIZONS):
            path[1,t,:,k]=hit[:,:,k].T.astype(float)@np.ascontiguousarray(fields[:,k,:])
        if t%1000==0:print("stress",t,round(time.monotonic()-start,2),flush=True)
    np.savez(OUT/"stress_paths.npz",values=path,keys=np.array(keys),fields=np.array(NAMES))
    return path


def main():
    q=Samples(revised=True)
    keys=sample_keys(locked())
    values=evaluate(q,keys)
    rows=[]
    for period in SPANS:
        for k,h in enumerate(HORIZONS):
            for name,v in (("daily",0),("cooldown",1),("dual",0),("inverse",0)):
                t=q.times(period,h) if name in ["daily","cooldown"] else windows(q,period,h,name)
                if not len(t):continue
                z=values[v,t,:,k,:]
                f=collapse(z)
                if v==0:
                    expected=q.calc(t,h,keys)
                    for key in ["net","win","random","peer"]:
                        np.testing.assert_allclose(f[key],expected[key],atol=1.e-10,equal_nan=True,rtol=0)
                rows.append(f.assign(key=keys,period=period,h=h,clock=name))
    final=pd.concat(rows,ignore_index=True)
    save(final,"stress")
    print(final.query("period=='full' and h==20 and key=='mirror'")[["clock","net","win","eligible_net","fee30","finance6"]].round(5))


if __name__=="__main__":main()
