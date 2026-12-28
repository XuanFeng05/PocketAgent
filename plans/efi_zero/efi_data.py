"""Local, close-only daily EFI states. No horizon or turn labels are used here."""
from pathlib import Path
import json,sys,time
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"turning_signals"))
from turns import (Study,VALID,BLOCK,JUMP,BUY,SELL,BUY_C,SELL_C,ELIG,WKUP,WKDOWN,
                   EFIUP,EFIDOWN,OUT as TURNS,PNAMES)
sys.path.insert(0,str(HERE.parent/"signal_followthrough"))
from after_exit import raw_map,rawread
OUT=TURNS.parent/"efi_zero_20261127"
H=[5,10,20,60]
SIDES=[1,-1]
ERAS=["test","early","late","middle","full","old","recent"]
MASK,BAND,OUTSIDE,SELL_BAND,SELL_EXT,UP,DOWN,FLAT,FLAT2,FIRST=[
    1<<i for i in range(10)]
DT=np.dtype([("code","i1"),("slow","i1"),("flags","<u2"),("ratio","<f4"),
             ("move","<f4"),("r5","<f4"),("vol","<f4"),("d","<f4"),("atr","<f4")])


def save(frame,name):
    OUT.mkdir(parents=True,exist_ok=True)
    frame.to_csv(OUT/(name+".csv"),encoding="utf-8-sig",index=False)


def read(name):
    return pd.read_csv(OUT/(name+".csv"),encoding="utf-8-sig")


def dump(name,data):
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/(name+".json")).write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf8")


def state():
    return np.load(OUT/"efi_states.npy",mmap_mode="r")


def avg(x,n):
    return pd.Series(x).ewm(span=n,adjust=False,min_periods=1).mean().to_numpy()


def atr14(c,l,h):
    prev=np.r_[c[0],c[:-1]]
    tr=np.maximum(h-l,np.maximum(abs(l-prev),abs(h-prev)))
    out=np.full(len(tr),np.nan)
    if len(tr)>=14:
        v=tr[13:].copy()
        v[0]=(tr[:14]/14).sum()
        out[13:]=pd.Series(v).ewm(alpha=1/14,adjust=False).mean()
    return out


def points(e):
    """+1..4 is below zero; -1..-4 above. Zero excluded from the sign tests."""
    prev=np.r_[np.nan,e[:-1]]
    twice_prev=np.r_[np.nan,prev[:-1]]
    a,b,c=np.abs(e),np.abs(prev),np.abs(twice_prev)
    once=(a<b)&(np.sign(e)==np.sign(prev))
    twice=once&(b<c)&(np.sign(prev)==np.sign(twice_prev))
    ratio=np.divide(a,b,out=np.full(len(e),np.nan),where=b>0)
    half=twice&(ratio<.5)
    code=-np.sign(e).astype("i1")*(1+once.astype("i1")+twice.astype("i1")+half.astype("i1"))
    return code,ratio


class Calendar:
    def __init__(self,days):
        self.date=pd.DatetimeIndex(days)
        w=self.date.to_period("W-SUN")
        self.group,unique=pd.factorize(w,sort=False)
        self.counts=np.bincount(self.group)
        self.left=np.r_[0,np.cumsum(self.counts)[:-1]]
        self.weekends=(unique.end_time.normalize()<=self.date[-1])&(unique.start_time>=self.date[0])
    def trend(self,t,c):
        w=self.group[t];idx=np.flatnonzero(np.r_[w[1:]!=w[:-1],True])
        n=np.diff(np.r_[-1,idx])
        ok=(n==self.counts[w[idx]])&self.weekends[w[idx]]
        idx=idx[ok]
        if not len(idx):return np.zeros(len(t),"i1")
        fast=avg(c[idx],13);slow=avg(c[idx],26)
        a=np.diff(fast,prepend=fast[0]);b=np.diff(slow,prepend=slow[0])
        side=np.where((a>0)&(b>0),1,np.where((a<0)&(b<0),-1,0))
        side[:26]=0
        return np.r_[0,side][np.searchsorted(idx,np.arange(len(t)),side="right")].astype("i1")


def one(t,c,h,l,v,calendar):
    dx=np.diff(c,prepend=c[0])
    dx[np.abs(dx)<np.abs(c)*1.e-12]=0.
    raw=v*dx
    fast=avg(raw,2);slow=avg(raw,13)
    code,r=points(fast);code13,_=points(slow)
    d13=avg(c,13);d26=avg(c,26)
    atr=atr14(c,l,h)
    lower=np.minimum(d13,d26);upper=np.maximum(d13,d26)
    wk=calendar.trend(t,c)
    ready=(np.arange(len(t))>=26)&(t-np.roll(t,2)==2)&np.isfinite(atr)&(atr>0)
    flags=np.zeros(len(t),dtype="u2")
    flat=dx==0
    for bit,yes in ((MASK,ready),(UP,wk==1),(DOWN,wk==-1),
        (BAND,(l>=lower)&(l<=upper)),(OUTSIDE,(l<lower)&(l>=lower-atr)),
        (SELL_BAND,(h>=lower)&(h<=upper)),(SELL_EXT,(h>upper)&(h<=upper+atr)),
        (FLAT,flat),(FLAT2,flat&np.r_[False,flat[:-1]]),
        (FIRST,code!=np.r_[0,code[:-1]])):
        flags[yes]|=bit
    out=np.zeros(len(t),DT)
    out["flags"]=flags;out["code"]=code;out["slow"]=code13
    out["ratio"]=np.where(np.isfinite(r),np.minimum(r,1000),np.nan)
    out["move"]=dx/np.r_[c[0],c[:-1]]
    out["d"]=c/d26-1.;out["atr"]=atr/c
    out["vol"]=v/pd.Series(v).shift(1).rolling(20).mean().to_numpy()
    out["r5"]=c/np.roll(c,5)-1.;out["r5"][:5]=np.nan
    return out,fast,slow,atr


def prices(q,s,locations,calendar):
    prices=q.bars[s]
    t=np.flatnonzero((prices["flag"]&VALID)!=0)
    raw=rawread(locations[q.stocks.symbol.iat[s]]).reindex(calendar.date[t])
    o,h,l,c,v=raw[["open","high","low","close","volume"]].to_numpy(float).T
    good=(o>0)&(h>0)&(l>0)&(c>0)&(v>0)&(h>=np.maximum(o,c)-1e-6)&(l<=np.minimum(o,c)+1e-6)
    factor=prices["cl"][t]/c
    good&=np.isclose(prices["op"][t],o*factor,atol=1e-6,rtol=1.1e-4)
    return t,prices["cl"][t],h*factor,l*factor,v,good


def chunks(q,s,t,ok):
    # No indicator is allowed to cross a quarantined corporate action or a mismatched quote.
    barrier=np.cumsum((q.bars["flag"][s]&BLOCK)>0)[t]+np.cumsum(~ok)
    return np.split(np.flatnonzero(ok),np.flatnonzero(np.diff(barrier[ok]))+1)


def build():
    q=Study();calendar=Calendar(q.days);files=raw_map()
    OUT.mkdir(parents=True,exist_ok=True)
    out=np.lib.format.open_memmap(OUT/"efi_states.npy",mode="w+",shape=(q.S,q.T),dtype=DT)
    records=[];time0=time.monotonic()
    for s in range(q.S):
        t,c,h,l,v,ok=prices(q,s,files,calendar)
        row=np.zeros(q.T,DT)
        for g in chunks(q,s,t,ok):
            if len(g)<27:continue
            row[t[g]]=one(t[g],c[g],h[g],l[g],v[g],calendar)[0]
        ref=q.f[s]["mask"]
        row["flags"][(ref&ELIG)==0]&=np.uint16(65535-MASK)
        active=(row["flags"]&MASK)!=0
        close_to=((row["code"]>=2)&active)
        fade=((row["code"]<=-2)&active)
        dis=active&((close_to!=((ref&EFIUP)>0))|(fade!=((ref&EFIDOWN)>0)))
        wk=active&((((row["flags"]&UP)>0)!=((ref&WKUP)>0))|(((row["flags"]&DOWN)>0)!=((ref&WKDOWN)>0)))
        records.append(dict(s=s,symbol=q.stocks.symbol.iat[s],quotes=len(t),bad=int((~ok).sum()),
                       active=int(active.sum()),buy=int(((row["code"]==4)&active).sum()),
                       sell=int(((row["code"]==-4)&active).sum()),signal_diffs=int(dis.sum()),weekly_diffs=int(wk.sum())))
        out[s]=row
        if (s+1)%600==0:print("EFI",s+1,round(time.monotonic()-time0,1),flush=True)
    out.flush()
    frame=pd.DataFrame(records);save(frame,"inputs")
    print(frame.drop(columns=["s","symbol"]).sum().to_string(),flush=True)


if __name__=="__main__":build()
