"""Offline common clocks for turn signals. A row id encodes a stock and a signal close."""
from pathlib import Path
import sys,time,json,hashlib
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"signal_pairs"))
from pair_data import (Tape,OUT as PAIR,BEAR,SOURCE,np,pd,data,bit,shock,tradable,
                       VALID,BLOCK,JUMP,BUY,SELL,BUY_C,SELL_C,LONG,SHORT,NORMAL,HOT,SHORT_OK)
from pair_engine import profit
OUT=PAIR.parent/"turning_signals_20261127"
FEATURE=np.dtype([(k,"<f4") for k in ("d","z","vol","rsi","r5","move","atr")]+[("mask","<u4")])
BASIC,ELIG,UPVOL,BEARVOL,TOP,BOTTOM,WICKUP,WICKDOWN,BOLLUP,BOLLDOWN,EFIUP,EFIDOWN,WKUP,WKDOWN,POS,NEG,DRY,RISE3,FALL3,RSIUP,RSIDOWN,HIGH10,LOW10,HIGHATR,LOWATR,ABOVE,BELOW,NEWVOL=[
    1<<i for i in range(28)]
PNAMES={"early":"2011—2018","middle":"2019—2021","late":"2022 年起","recent":"最近四年",
        "test":"2019 年起","full":"2011 年起","old":"1997—2010"}
SIDES={1:"buy",-1:"sell"}


def save(x,name):
    OUT.mkdir(parents=True,exist_ok=True)
    x.to_csv(OUT/(name+".csv"),index=False,encoding="utf-8-sig")


def read(name):
    return pd.read_csv(OUT/(name+".csv"),encoding="utf-8-sig")


def doc(name,record):
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/(name+".json")).write_text(json.dumps(record,ensure_ascii=False,allow_nan=False,indent=2),encoding="utf8")


def obj(name):
    return json.loads((OUT/(name+".json")).read_text(encoding="utf8"))


def build():
    a=Tape();m=data()
    OUT.mkdir(exist_ok=True,parents=True)
    assert np.array_equal(a.days,m.days)
    assert np.array_equal(a.symbols.symbol,m.names)
    f=np.lib.format.open_memmap(OUT/"technical.npy",dtype=FEATURE,mode="w+",shape=a.bars.shape)
    # Separate array for evaluation. Never an input to current-day alert generation.
    ranges=np.lib.format.open_memmap(OUT/"ranges.npy",dtype="<f4",mode="w+",shape=(*a.bars.shape,2))
    tick=time.monotonic();count=0
    for first in range(0,m.end,64):
        sl=slice(first,min(first+64,m.end))
        q=m.bar[sl].T
        quotes=a.bars[:,sl]
        v=q["valid"]>0
        valid=(quotes["flag"]&VALID)>0
        elig=v&tradable(q)&valid
        count+=int(elig.sum())
        masks=np.zeros(q.shape,"u4")
        for flag,rule in ((BASIC,v),(ELIG,elig),(UPVOL,shock(q)),(BEARVOL,q["vol"]>=3.),
              (POS,q["c"]>q["o"]),(NEG,q["c"]<q["o"]),(DRY,q["vol"]<1.)):
            masks[rule]|=flag
        for flag,k in [(TOP,93),(BOTTOM,94),(WICKUP,89),(WICKDOWN,88),(BOLLUP,77),
               (BOLLDOWN,76),(EFIUP,33),(EFIDOWN,34),(WKUP,0),(WKDOWN,1),(RISE3,95),
               (FALL3,96),(RSIUP,58),(RSIDOWN,59),(HIGH10,21),(LOW10,22),
               (HIGHATR,29),(LOWATR,30),(ABOVE,6),(BELOW,7),(NEWVOL,86)]:
            masks[bit(q,k)]|=flag
        z=np.empty(q.shape,FEATURE)
        for k in FEATURE.names[:-1]:z[k]=q[k]
        z["mask"]=masks
        f[:,sl]=z
        adjust=np.divide(quotes["cl"],q["c"],out=np.zeros_like(q["c"]),where=valid)
        values=np.stack([q["l"]*adjust,q["h"]*adjust],axis=-1)
        assert np.all(values[:,:,0]<=np.minimum(quotes["op"],quotes["cl"])+1e-7)
        assert np.all(values[:,:,1]>=np.maximum(quotes["op"],quotes["cl"])-1e-7)
        ranges[:,sl]=values
        assert not (((quotes["signal"]&(LONG|SHORT))>0)&~elig).any()
        if first%1024==0:print("inputs",first,count,round(time.monotonic()-tick,1),flush=True)
    f.flush();ranges.flush()
    doc("inputs",dict(days=m.end,stocks=len(m.names),first=m.days[0],last=m.days[-1],eligible=count))
    print("verified",a.bars.shape,count,flush=True)


class Study:
    def __init__(self):
        self.tape=Tape()
        self.bars=self.tape.bars
        self.days=self.tape.days
        self.stocks=self.tape.symbols
        self.S,self.T=self.bars.shape
        self.periods=dict(self.tape.periods)
        self.periods["test"]=[self.periods["middle"][0],self.T]
        self.years=self.days.astype("datetime64[Y]").astype(int)+1970
        self.f=np.load(OUT/"technical.npy",mmap_mode="r")
        assert self.f.shape==self.bars.shape
        self.flat=self.bars.reshape(-1)
    def span(self,p):return self.periods[p]
    def ids(self,s,t):
        return np.asarray(s,dtype=np.int32)*self.T+np.asarray(t,dtype=np.int32)
    def restrict(self,z,p,margin=0,right=0):
        lo,hi=self.span(p)
        dates=z%self.T
        return z[(dates>=lo+margin)&(dates<hi-right)]
    def traded(self,z,side):
        return (self.flat["flag"][z+1]&(BUY if side==1 else SELL))!=0
    def signal(self,side):
        return np.flatnonzero((self.flat["signal"]&(LONG if side==1 else SHORT))>0).astype("i4")


if __name__=="__main__":build()
