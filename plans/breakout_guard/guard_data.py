"""The original warning calendar and execution constraints, reconstructed as of a supplied end."""
from __future__ import annotations

import sys,os,time,math,json
from pathlib import Path
from dataclasses import dataclass

for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(HERE.parent/"stock_skill"))
from app_layer.research_storage import study_command
from skills_data import (Study, panel, load, calendar, TURNS, OUT as PRIOR, np, pd, VALID, BUY, SELL,
                         BUY_C, SELL_C, BLOCK, JUMP, STRICT_BUY, STRICT_SELL, hac, holm, blocks)
sys.path.insert(0,str(HERE))
OUT=PRIOR.parent/"breakout_guard_20261127"
FEE=.001
FLOOR=np.float32(.10)
RESET=np.float32(.50)
CROSS={"dev":(2019,2023),"late":(2024,2026),"early":(2014,2018),"full":(2019,2026)}


def save(frame,name):
    path=OUT/(name+".csv")
    path.parent.mkdir(parents=True,exist_ok=True)
    frame.to_csv(path,encoding="utf-8-sig",index=False)


def read(name):return pd.read_csv(OUT/(name+".csv"),encoding="utf-8-sig")


def write(name,data):
    path=OUT/(name+".json");path.parent.mkdir(exist_ok=True,parents=True)
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf8")


def blank(values,fill=np.nan):
    return np.full(len(values),fill,dtype=float)


class Market:
    def __init__(self):
        self.q=Study();self.p=panel()
        self.days=self.q.days;self.years=self.q.years;self.n=self.q.T
        self.o=self.p["open"];self.c=self.p["close"];self.flag=self.p["flag"]
        self.ready=self.p["valid"];self.bar=self.p["barrier"]
        self.range=np.load(TURNS/"ranges.npy",mmap_mode="r")
        self.c0=int(self.q.span("test")[0]);self.e0=self.jan(2014)
        self.new=load("history")[:,:,2];self.past=load("past_scores")[:,:,2]
        self.board=self.q.stocks.board.to_numpy()
        self.symbol=self.q.stocks.symbol.to_numpy()
        self.names=self.q.stocks.name.fillna("").to_numpy()
        self.cal=calendar(self.q)
        idx=load("index")[:,0]
        self.index=np.ones(self.n)
        self.index[-len(idx):]=np.exp(np.cumsum(np.log1p(idx)))
        assert len(self.past)==self.c0-self.e0 and len(self.new)==self.n-self.c0

    def jan(self,y):
        return int(self.years.searchsorted(y))

    def rank(self,t,s):
        if np.isscalar(t):
            return self.new[t-self.c0,s] if t>=self.c0 else self.past[t-self.e0,s]
        t,s=np.broadcast_arrays(t,s)
        ans=np.full(t.shape,np.nan,'f4')
        for a,b,data in [(self.e0,self.c0,self.past),(self.c0,self.n,self.new)]:
            z=(t>=a)&(t<b)
            ans[z]=data[t[z]-a,s[z]]
        return ans

    def atr(self,t,s):return self.q.f["atr"][s,t].astype(float)*self.c[t,s]
    def valid(self,t,s):return (self.flag[t,s]&VALID)>0
    def high(self,t,s):return np.maximum(self.range[s,t,1],np.maximum(self.o[t,s],self.c[t,s]))
    def low(self,t,s):return np.minimum(self.range[s,t,0],np.minimum(self.o[t,s],self.c[t,s]))


@dataclass
class Book:
    period:str
    lo:int
    hi:int
    s:np.ndarray
    first:np.ndarray
    tape:pd.DataFrame
    excluded:int
    delay:int=0
    strict:bool=False

    @property
    def cohort(self):return self.first==self.lo+1+self.delay

    def quote(self,market,when):
        return np.where(when<self.hi,market.o[np.minimum(when,self.hi-1),self.tape.s.to_numpy()],
                       market.c[self.hi-1,self.tape.s.to_numpy()])


def reference(m,period="dev",*,delay=0,strict=False,annual=False):
    """Original C rule. Every alert resets the 20-date clock, including those while out."""
    if isinstance(period,tuple):a,b=period
    elif isinstance(period,str):a,b=CROSS[period]
    else:a=b=int(period);annual=True
    anchor=m.c0 if a>=2019 else m.e0
    lo=max(anchor,m.jan(a)-int(annual))
    hi=m.jan(b+1)
    z=(m.new if a>=2019 else m.past)[lo-anchor:hi-anchor]
    buy=STRICT_BUY if strict else BUY
    sell=STRICT_SELL if strict else SELL
    # Names enter on the first eligible close followed by an executable purchase.
    n=1 if annual else hi-lo-1-delay
    valid=np.isfinite(z[:n])&((m.flag[lo+1+delay:lo+1+delay+n]&buy)>0)
    valid&=m.bar[lo:lo+n]==m.bar[lo+1+delay:lo+1+delay+n]
    s=np.flatnonzero(valid.any(axis=0))
    first=lo+1+delay+valid[:,s].argmax(axis=0)
    clean=m.bar[first,s]==m.bar[hi-1,s]
    excluded=int((~clean).sum());s=s[clean];first=first[clean]
    del valid
    clock=np.zeros(len(s),int);until=np.full_like(clock,-1);source=until.copy()
    held=np.zeros(len(s),bool);last=np.full_like(clock,-1)
    events=np.empty((len(s)*(2+(hi-lo)//20),5),np.int32)
    k=0
    for t in range(lo+1+delay,hi):
        u=t-1-delay
        ranks=z[u-lo,s];flags=m.flag[t,s]
        initial=t==first
        alarm=(t>=first)&(t>=clock)&(ranks<=FLOOR)
        clock[alarm]=t+20
        start=alarm&(initial|held)
        until[start]=t+18;source[start]=u
        exit_now=held&(t<=until)&((flags&sell)>0)
        defer=initial&alarm
        restore=(t>first)&~held&(ranks>RESET)&((flags&buy)>0)
        ix=np.flatnonzero(exit_now|defer);end=k+len(ix)
        if len(ix):
            events[k:end,0]=s[ix];events[k:end,1]=source[ix]
            events[k:end,2]=t;events[k:end,3]=hi;events[k:end,4]=initial[ix]
            last[ix]=np.arange(k,end)
        if restore.any():
            assert (last[restore]>=0).all()
            events[last[restore],3]=t
        held[exit_now]=False
        held[restore|(initial&~defer)]=True
        until[restore]=-1
        k=end
    df=pd.DataFrame(events[:k].copy(),columns=["s","signal","sold","back","initial"])
    df["initial"]=df.initial.astype(bool)
    df["closed"]=df.back<hi
    df["year"]=m.years[df.signal.to_numpy()]
    book=Book(str(period),lo,hi,s,first,df,excluded,delay,strict)
    df["exit_price"]=m.o[df.sold,df.s]
    df["in_price"]=book.quote(m,df.back.to_numpy())
    df["change"]=df.in_price/df.exit_price-1
    df["span"]=df.back-df.sold
    df["score"]=m.rank(df.signal.to_numpy(),df.s.to_numpy())
    if period=='full' and delay==0 and not strict:
        cols=["s","signal","sold","back","initial","closed","change"]
        old=pd.read_parquet(PRIOR/"recovery_intervals.parquet",columns=cols)
        sort=lambda d:d[cols].sort_values(["s","sold"]).reset_index(drop=True)
        pd.testing.assert_frame_equal(sort(old),sort(df),check_dtype=False,rtol=1.e-10,atol=1.e-11)
    return book
