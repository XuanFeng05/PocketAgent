"""Features are functions of a stock and a decision close. No execution or future prices."""
from guard_data import *


def describe(m,t,s):
    t=np.asarray(t,int);s=np.asarray(s,int)
    v=m.q.f
    o=m.o[t,s];c=m.c[t,s];h=m.high(t,s);l=m.low(t,s)
    atr=m.atr(t,s);c1=m.c[t-1,s];den=np.maximum(atr,1.e-12)
    def growth(n):
        start=m.c[t-n,s]
        return np.divide(c,start,out=np.full(len(t),np.nan),where=start>0)-1
    def relative(n):
        return (1+growth(n))*m.index[t-n]/m.index[t]-1
    def finish(h,l):
        return np.divide(c-l,h-l,out=np.full(len(c),.5),where=h>l)
    clv=finish(h,l)
    # The high/low cache uses float32 and close uses float64. Snap ties
    # within one part per million of price instead of splitting midpoint closes.
    clv=np.where(np.abs(c-.5*(h+l))<=c*1.e-6,.5,clv)
    highday=h<=c*(1.+1.e-6)
    level=m.flag[t,s]
    highlock=(level&(VALID|BUY_C|JUMP))==VALID
    # Open and intraday attributes refer to the day t itself.
    f=dict(t=t,s=s,board=m.board[s],close=c,high=h,low=l,atr=atr,atrp=atr/c,clv=clv,highday=highday,
          lock=highlock,openlock=(level&(VALID|BUY|JUMP))==VALID,
          jump=(level&JUMP)>0,body=(c-o)/den,upper=(h-np.maximum(o,c))/den,lower=(np.minimum(o,c)-l)/den,
          spread=(h-l)/den,gap=o/c1-1,bias=m.p["bias"][t,s],rsi=v["rsi"][s,t],z=v["z"][s,t],
          vol=v["vol"][s,t],liq=m.p["liq"][t,s],below=m.cal.below.to_numpy()[t],advance=m.cal.inc.to_numpy()[t])
    for n in (1,2,3,5,10,20,60,120,250):
        f[f"r{n}"]=growth(n)
        f[f"x{n}"]=relative(n)
    f["lead"]=m.c[t-5,s]/m.c[t-60,s]*m.index[t-60]/m.index[t-5]-1
    a=t[:,None]-np.arange(21)
    fl=m.flag[a,s[:,None]]
    lock=(fl&(VALID|BUY_C|JUMP))==VALID
    vol=v["vol"][s[:,None],a]
    f["priorlock"]=lock[:,1:6].any(1)
    f["recentlock"]=lock[:,:6].any(1)
    f["firstlock"]=highlock&~lock[:,1:].any(1)
    f["streak"]=(lock.cumprod(1)).sum(1)
    f["vol5"]=np.nanmean(vol[:,:5],axis=1)
    f["previous_volume"]=np.nanmean(vol[:,1:6],axis=1)
    f["up5"]=(m.c[a[:,:5],s[:,None]]>m.c[a[:,1:6],s[:,None]]).sum(1)
    f["low5"]=m.low(a[:,:5],s[:,None]).min(1)
    f["avg5"]=m.c[a[:,:5],s[:,None]].mean(1)
    f["trend5"]=(c-f['avg5'])/den
    f["atr_lag"]=m.atr(t-5,s)
    f["atr_jump"]=atr/np.maximum(f["atr_lag"],1.e-12)
    f["retreat"]=(m.high(a[:,:5],s[:,None]).max(1)-c)/den
    for k in (20,60,250):
        dates=t[:,None]-1-np.arange(k)
        alive=m.valid(dates,s[:,None])
        n=alive.sum(1)
        f[f"n{k}"]=n
        before=m.c[dates,s[:,None]]
        highest=np.max(np.where(alive,before,0.),axis=1)
        lowest=np.min(np.where(alive,before,np.inf),axis=1)
        f[f"break{k}"]=np.divide(c,highest,out=np.full(len(c),np.nan),where=highest>0)-1.
        f[f"band{k}"]=np.where(n>=1,(highest-lowest)/c,np.nan)
        if k<=60:
            high=m.high(dates,s[:,None])
            top=np.max(np.where(alive,high,0.),axis=1)
            f[f"top{k}"]=top
            f[f"new{k}"]=(c>top*(1.+1.e-6))&(n==k)
            f[f"through{k}"]=(h>top*(1.+1.e-6))&(c<=top*(1.+1.e-6))&(n==k)
            f[f"margin{k}"]=(c-top)/den
            f[f"age{k}"]=np.argmax(np.where(alive,high,0.),axis=1)+1
            low=m.low(dates,s[:,None])
            f[f"squeeze{k}"]=(top-low.min(1))/np.maximum(f["atr_lag"],1.e-12)
            if k==60:
                # Time spent in a prior range and direction leading up to the alert.
                old=np.max(high[:,5:],axis=1)
                recent=np.column_stack([c,before[:,:4]])
                f["above"]=np.sum(recent>old[:,None],axis=1)
                f["hold_high"]=(np.min(recent[:,:2],axis=1)>old)&(n==60)
                f["tested"]=(np.min(low[:,:4],axis=1)<=old)&(np.max(before[:,:4],axis=1)>old)&(c>old)&(n==60)
                f["old_high"]=old
                f["quiet"]=(np.max(high[:,1:11],1)-np.min(low[:,1:11],1))<(np.max(high[:,11:41],1)-np.min(low[:,11:41],1))*.6
    f["efficiency"]=np.divide(c-m.c[t-20,s],np.abs(np.diff(m.c[a,s[:,None]],axis=1)).sum(1)+1.e-10)
    return pd.DataFrame(f)


def features(m,book):
    d=book.tape
    rows=[]
    for start in range(0,len(d),11000):
        z=d.iloc[start:start+11000]
        rows.append(describe(m,z.signal.to_numpy(),z.s.to_numpy()))
    return pd.concat(rows,ignore_index=True)


def outcomes(m,book):
    d=book.tape
    t=d.sold.to_numpy();s=d.s.to_numpy()
    p=m.o[t,s]
    out={}
    r=np.arange(60)[None,:]+t[:,None]
    ix=np.minimum(r,book.hi-1)
    ok=(r<book.hi)&m.valid(ix,s[:,None])
    y=np.where(ok,m.c[ix,s[:,None]]/p[:,None]-1,np.nan)
    for h in (1,2,3,5,10,20,60):
        out[f"f{h}"]=y[:,h-1]
        row=t+h
        mark=m.o[np.minimum(row,book.hi-1),s]/p-1
        out[f"o{h}"]=np.where((row<book.hi)&m.valid(np.minimum(row,book.hi-1),s),mark,np.nan)
    for h in (5,20,60):
        known=(t+h<=book.hi)
        out[f"mfe{h}"]=np.where(known,np.nanmax(y[:,:h],axis=1),np.nan)
        out[f"mae{h}"]=np.where(known,np.nanmin(y[:,:h],axis=1),np.nan)
    for h,u,l in ((60,.20,-.10),(20,.10,-.10)):
        # The first threshold reached on quoted closes. A suspended day cannot trigger.
        # Decimal price ratios such as 12/10 and 9/10 are not exactly
        # representable. A close on the barrier counts as a touch.
        hit_up=y[:,:h]>=u-1.e-10;hit_down=y[:,:h]<=l+1.e-10
        first_up=np.where(hit_up.any(1),hit_up.argmax(1),h)
        first_down=np.where(hit_down.any(1),hit_down.argmax(1),h)
        done=(t+h<=book.hi)&(ok[:,:h].sum(axis=1)>=int(.8*h))
        out[f"run{h}"]=np.where(done,(first_up<first_down).astype(int),np.nan)
        out[f"fail{h}"]=np.where(done,(first_down<first_up).astype(int),np.nan)
    return pd.DataFrame(out)


def write_features(m,book):
    tm=time.monotonic()
    f=features(m,book)
    f.to_parquet(OUT/(book.period+"_features.parquet"),index=False)
    z=outcomes(m,book)
    z.to_parquet(OUT/(book.period+"_outcomes.parquet"),index=False)
    book.tape.to_parquet(OUT/(book.period+"_base.parquet"),index=False)
    print(book.period,len(book.s),book.cohort.sum(),book.excluded,len(f),round(time.monotonic()-tm,1),flush=True)


def get_features(book):
    df=pd.read_parquet(OUT/(book.period+"_features.parquet"))
    assert np.array_equal(df.t,book.tape.signal) and np.array_equal(df.s,book.tape.s)
    return df


if __name__=="__main__":
    with study_command(OUT):
        OUT.mkdir(exist_ok=True,parents=True)
        market=Market()
        for name in sys.argv[1:] or ["dev"]:
            write_features(market,reference(market,name))
