"""Volume-free and volume-only comparators calculated on exactly the same observation rows."""
from force_lab import *
BENCH=np.dtype([(k,"<f4") for k in ("price","vol","gap","mom","daily","size","prev_atr","prev_bias")]+
               [("previous","i1"),("time20","i1"),("v_time20","i1"),("same3","i1"),("shock","i1"),("complete40","i1")])


def bench():
    return np.load(OUT/"bench.npy",mmap_mode="r")


def previous_count(mask,n):
    """Count in market dates [t-n,t), exclusive of current."""
    total=np.r_[0,np.cumsum(mask)[:-1]]
    return total-np.r_[np.zeros(min(n,len(total)),int),total[:-n]]


def rolling(x,n=20):
    return pd.Series(x).shift().rolling(n).mean().to_numpy()


def features(t,c,v,op,r,ext):
    dc,dp,force=smoothed(c,v)
    base=rolling(abs(dc))
    vol=v/rolling(v)
    z=np.zeros(len(c),BENCH)
    z["price"]=np.divide(-dp,base,out=np.full(len(c),np.nan),where=base>0)
    z["vol"]=vol;z["size"]=rolling(c*v)
    z["mom"]=lag(c)/np.roll(c,6)-1
    z["prev_atr"]=lag(r["atr"]);z["prev_bias"]=lag(r["d"])
    z["daily"]=dc/np.r_[c[0],c[:-1]]
    z["complete40"][40:]=(t[40:]-t[:-40])==40
    z["gap"]=op/np.r_[c[0],c[:-1]]-1
    z["previous"]=lag(ext)
    z["time20"]=previous_count(ext!=0,20)
    z["v_time20"]=previous_count(vol>=2,20)
    z["same3"]=lag(lag(ext))
    z["shock"]=vol>=2
    return z


def build():
    q=Study();cal=Calendar(q.days);source=raw_map();r=events();f=lab();st=state()
    out=np.lib.format.open_memmap(OUT/"bench.npy",mode="w+",dtype=BENCH,shape=(len(r),))
    bounds=np.searchsorted(r["s"],np.arange(q.S+1))
    t0=time.monotonic()
    for s in range(q.S):
        sl=slice(bounds[s],bounds[s+1])
        if sl.stop==sl.start:continue
        t,c,h,l,v,ok=prices(q,s,source,cal)
        row=np.zeros(q.T,BENCH)
        for g in chunks(q,s,t,ok):
            if len(g)<27:continue
            u=t[g];dc,ep,ef=smoothed(c[g],v[g])
            base=rolling(abs(dc*v[g]))
            y=np.divide(-ef,base,out=np.zeros(len(g)),where=base>0)
            ext=np.where(y>=2.,1,np.where(y<=-2.,-1,0))
            row[u]=features(u,c[g],v[g],q.bars["op"][s,u],st[s,u],ext)
        ix=r["t"][sl]
        out[sl]=row[ix]
        ready=f["ready"][sl]>0
        # Identify old feed discrepancies without retroactively altering the reference.
        np.testing.assert_allclose(out["vol"][sl][ready],r["vol"][sl][ready],rtol=1e-5,atol=1e-7)
        np.testing.assert_allclose(out["daily"][sl][ready],r["move"][sl][ready],rtol=1e-5,atol=1e-7)
        if (s+1)%1200==0:print("bench",s+1,round(time.monotonic()-t0,1),flush=True)
    out.flush()
    print(len(out),flush=True)


if __name__=="__main__":build()
