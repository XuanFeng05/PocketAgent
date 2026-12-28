"""Signal definitions fixed in PROTOCOL.md. No observed future prices in this module."""
from pathlib import Path
import sys,time,json,math
import numpy as np,pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"efi_zero"))
from efi_data import (Study,Calendar,prices,chunks,avg,points,raw_map,state,MASK,UP,DOWN,H,SIDES,ERAS,
                      OUT as EFI,ELIG,VALID,BLOCK,JUMP,BUY,SELL,BUY_C,SELL_C)
from efi_events import events,clock,direction
from efi_stats import hac,holm,blocks,safe,contrast,descriptive
OUT=EFI.parent/"efi_patterns_20261127"
HYP=["volume","div","price","dry","reclaim","prior","extreme","cross","wick","far_div"]
LABELS=dict(volume="仅 EFI 条件 / 仅价格条件",div="背离 / 未背离",price="价格动量背离 / 未背离",
    dry="缩量 / 未缩量",reclaim="盘中越界收回后背离 / 未背离",prior="首次靠近前压力极端 / 其余首次靠近",
    extreme="极端压力 / 其余同侧",cross="极端后过零 / 仍在原侧",wick="极端当日收回半幅 / 未收回",
    far_div="价格远离均线时背离 / 未背离")
# Values are stored on the same stock/session keys as efi_zero's complete observations.
FD=np.dtype([("price","i1"),("continuous","i1"),("first","i1"),("cross","i1"),("recover","i1"),
             ("strength","<f4"),("yesterday","<f4"),("a","<f4"),("rel","<f4"),("daily","<f4"),
             ("width","<f4"),("where","<f4"),("ready","u1"),("ext","i1"),
             ("div_side","i1"),("price_side","i1"),("reclaim_low","i1"),("reclaim_high","i1"),("back","i1"),
             ("fratio","<f4"),("pratio","<f4"),("vratio","<f4"),
             ("bounce","<f4"),("breach","<f4"),("fpos","i1"),("ppos","i1"),("vpos","i1")])


def save(x,name):
    OUT.mkdir(parents=True,exist_ok=True)
    x.to_csv(OUT/(name+".csv"),encoding="utf-8-sig",index=False)


def read(name):
    return pd.read_csv(OUT/(name+".csv"),encoding="utf-8-sig")


def lab():
    return np.load(OUT/"features.npy",mmap_mode="r")


def lag(x):
    out=np.empty_like(x);out[1:]=x[:-1];out[0]=0
    return out


def smoothed(c,v):
    dc=np.diff(c,prepend=c[0])
    dc[abs(dc)<abs(c)*1e-12]=0.
    return dc,avg(dc,2),avg(dc*v,2)


def minima(x):
    return np.minimum(x,np.minimum(lag(x),lag(lag(x))))


def reference(price,c,side,ok,window=20,interval=5,bounce=.05,intraday=False):
    """Most recent tie of the PRECEDING window. Only intervening closes can qualify a recovery."""
    if len(c)<=window:return np.empty(0,int),np.empty(0,int),np.empty(0,float)
    v=np.lib.stride_tricks.sliding_window_view(side*price,window)[:-1]
    best=v.min(axis=1)
    eligible=ok[window:]&(side*price[window:]<best*(1-side*1.e-11))
    if intraday:eligible&=side*c[window:]>best+1.e-11*abs(best)
    t=window+np.flatnonzero(eligible)
    if not len(t):return t,t,np.empty(0,float)
    target=best[t-window,None]
    p=t-1-np.argmax(v[t-window,::-1]<=target+1.e-11*abs(target),axis=1)
    live=t-p>=interval;t=t[live];p=p[live]
    if not len(t):return t,p,np.empty(0,float)
    mid=t[:,None]-np.arange(1,window)
    rally=np.where(mid>p[:,None],side*(c[mid]/price[p,None]-1),-np.inf).max(axis=1)
    valid=rally>=bounce-1.e-10
    return t[valid],p[valid],rally[valid]


def signals(t,c,h,l,v):
    n=len(c);out=np.zeros(n,FD)
    if n<27:return out
    for col in ("fratio","pratio","vratio","bounce","breach","where","strength","yesterday"):
        out[col].fill(np.nan)
    dc,ep,ef=smoothed(c,v)
    code,_=points(ef)
    out["price"]=points(ep)[0]
    out["continuous"]=code
    span=h-l
    out["where"]=np.divide(c-l,span,out=np.full(n,np.nan),where=span>1.e-9)
    out["width"]=span/c
    out["ready"][23:]=(t[23:]-t[:-23])==23
    ok=out["ready"]>0
    base=pd.Series(abs(dc*v)).shift().rolling(20).mean().to_numpy()
    strength=np.divide(-ef,base,out=np.full(n,np.nan),where=base>0)
    out["strength"]=strength;out["yesterday"]=lag(strength)
    out["ext"]=np.where(strength>=2.,1,np.where(strength<=-2.,-1,0))
    out["a"]=ef
    out["rel"]=ep/c
    out["daily"]=dc/c
    v3=v+lag(v)+lag(lag(v))
    for side,extreme in ((1,l),(-1,h)):
        first=(code*side>=2)&(lag(code)*side<2)
        out["first"][first]=side
        responding=(lag(out["ext"])*side==1)&(side*(ef-lag(ef))>0)
        out["recover"][responding]=side
        out["cross"][responding&(side*ef>0)]=side
        f=minima(side*ef);p=minima(side*ep)
        ix,ref,rally=reference(c,c,side,ok)
        out["back"][ix]=ix-ref
        out["bounce"][ix]=rally
        out["breach"][ix]=-side*(c[ix]/c[ref]-1)
        vf=(f[ix]<0)&(f[ref]<0)
        vp=(p[ix]<0)&(p[ref]<0)
        w=ix[vf];j=ref[vf]
        out["div_side"][w]=side
        out["fratio"][w]=f[w]/f[j]
        out["fpos"][w]=(f[w]>f[j]).astype("i1")
        out["vratio"][w]=v3[w]/v3[j]
        out["vpos"][w]=(v3[w]<v3[j]).astype("i1")
        w=ix[vp];j=ref[vp]
        out["price_side"][w]=side
        out["pratio"][w]=p[w]/p[j]
        out["ppos"][w]=(p[w]>p[j]).astype("i1")
        ix,ref,_=reference(extreme,c,side,ok,intraday=True)
        both=(f[ix]<0)&(f[ref]<0)
        w=ix[both];j=ref[both]
        # One wide daily candle can both reclaim the prior low and reject the prior high.
        out["reclaim_low" if side>0 else "reclaim_high"][w]=1+(f[w]>f[j]).astype("i1")
    return out


def build():
    q=Study();calendar=Calendar(q.days);files=raw_map();e=events()
    bounds=np.searchsorted(e["s"],np.arange(q.S+1))
    OUT.mkdir(parents=True,exist_ok=True)
    y=np.lib.format.open_memmap(OUT/"features.npy",mode="w+",dtype=FD,shape=(len(e),))
    start=time.monotonic()
    for s in range(q.S):
        sl=slice(bounds[s],bounds[s+1])
        if not sl.stop-sl.start:continue
        t,c,h,l,v,ok=prices(q,s,files,calendar)
        rows=np.zeros(q.T,FD)
        for g in chunks(q,s,t,ok):
            if len(g)<27:continue
            rows[t[g]]=signals(t[g],c[g],h[g],l[g],v[g])
        y[sl]=rows[e["t"][sl]]
        assert np.array_equal(y["continuous"][sl],e["code"][sl]),s
        if (s+1)%600==0:print("signals",s+1,round(time.monotonic()-start,1),flush=True)
    y.flush()
    print("eligible",len(e),"continuous",int(y["ready"].sum()),flush=True)


if __name__=="__main__":build()
