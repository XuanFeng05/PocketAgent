"""Common, close-time-only two-probe sample for EFI2, EFI13 and corresponding price changes."""
from force_bench import *
WINDOWS=[10,20,40]
FIELDS=["ef2","dp2","ef13","dp13"]


def classify(x,t,p,side):
    u=minima(side*x)
    return np.where((u[t]<0)&(u[p]<0),(u[t]>u[p]).astype("i1"),-1).astype("i1")


def probes(t,c,h,l,v):
    dc,ep,ef=smoothed(c,v)
    outputs=[]
    pressure=(ef,ep,avg(dc*v,13),avg(dc,13))
    for w in WINDOWS:
        ok=np.zeros(len(t),bool)
        ok[w+3:]=(t[w+3:]-t[:-(w+3)])==w+3
        for side,extreme in [(1,l),(-1,h)]:
            idx,p,rally=reference(extreme,c,side,ok,window=w)
            if not len(idx):continue
            rec=dict(t=t[idx],p=t[p],side=np.full(len(idx),side),window=np.full(len(idx),w),
                reclaim=side*(c[idx]-extreme[p])>1.e-11*extreme[p],rally=rally,
                breach=-side*(extreme[idx]/extreme[p]-1),distance=side*(c[idx]/extreme[p]-1))
            for name,series in zip(FIELDS,pressure):
                rec[name]=classify(series,idx,p,side)
            outputs.append(rec)
    return outputs


def build():
    q=Study();cal=Calendar(q.days);files=raw_map();ev=events()
    ids=ev["s"].astype(np.int32)*q.T+ev["t"]
    bounds=np.searchsorted(ids,np.arange(q.S+1)*q.T)
    allrows=[];buffer=[];t0=time.monotonic()
    for s in range(q.S):
        if bounds[s]==bounds[s+1]:continue
        t,c,h,l,v,ok=prices(q,s,files,cal)
        for g in chunks(q,s,t,ok):
            if len(g)<27:continue
            for v0 in probes(t[g],c[g],h[g],l[g],v[g]):
                idx=v0["t"]+s*q.T
                # Search this stock only so NumPy never promotes a full multi-million-row index.
                a,b=bounds[s:s+2]
                loc=np.minimum(a+np.searchsorted(ids[a:b],idx),b-1)
                take=ids[loc]==idx
                if not take.any():continue
                rows={k:values[take] for k,values in v0.items()}
                rows.update(s=np.full(take.sum(),s),index0=loc[take])
                buffer.append(rows)
        if s%128==0 or s+1==q.S:
            if buffer:
                allrows.append(pd.DataFrame({k:np.concatenate([row[k] for row in buffer]) for k in buffer[0]}))
                buffer=[]
        if (s+1)%1000==0:print("raw",s+1,round(time.monotonic()-t0,1),flush=True)
    if buffer:allrows.append(pd.DataFrame({k:np.concatenate([row[k] for row in buffer]) for k in buffer[0]}))
    frame=pd.concat(allrows,ignore_index=True)
    assert not frame.duplicated(["window","s","side","t"]).any()
    assert ((frame.t-frame.p>=5)&(frame.t-frame.p<=frame.window)).all()
    assert (frame.rally>=.05-1e-10).all()
    frame.to_parquet(OUT/"probes.parquet",index=False)
    print(frame.groupby(["window","side"]).size().to_string(),flush=True)


if __name__=="__main__":build()
