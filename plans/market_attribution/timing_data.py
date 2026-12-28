"""Shared fixed calendar and benchmark universe. Local artefacts only."""
import os,sys,json,time,math
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"factor_increment"))
from increment_data import (np,pd,Study,Alerts,inputs,ELIG,VALID,BLOCK,JUMP,BUY,SELL,BUY_C,SELL_C,
     HORIZONS,SPANS,TITLES,SIDES,TURNS,PAIR,SOURCE,EFI,profit,OUT as INC,safe,blocks,hac,holm,data,
     era,load_sets,throttle)
from trade_clock import load_legs,unfiltered,engine
from pair_data import SHORT_OK,STRICT_BUY,STRICT_SELL
OUT=INC.parent/"market_attribution_20261127"
DATES=["early","test","middle","late","full","old"]
# Calendar-major, a cached last-known value never establishes eligibility.
DT=np.dtype([("open","<f8"),("close","<f8"),("flag","<u2"),("valid","u1"),("barrier","<u2"),
    ("liq","<f4"),("atr","<f4"),("bias","<f4"),("r5","<f4"),("r20","<f4"),("gap","<f4")])


def save(frame,name):
    OUT.mkdir(exist_ok=True,parents=True)
    frame.to_csv(OUT/(name+".csv"),index=False,encoding="utf-8-sig")


def read(name):
    return pd.read_csv(OUT/(name+".csv"),encoding="utf-8-sig",low_memory=False)


def doc(name,data):
    OUT.mkdir(exist_ok=True,parents=True)
    (OUT/(name+".json")).write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,indent=2),encoding="utf8")


def obj(name):
    return json.loads((OUT/(name+".json")).read_text(encoding="utf8"))


def calendar(q):
    c=pd.read_csv(INC/"calendar.csv",encoding="utf-8-sig",float_precision="round_trip")
    assert np.array_equal(c.date.to_numpy(),q.days)
    return c


def panel():
    return np.load(OUT/"calendar_panel.npy",mmap_mode="r")


def tape(p="test",side=1):
    f=pd.read_parquet(OUT/("trades_"+p+".parquet"))
    return f if not side else f[f.side==side].reset_index(drop=True)


def prepare(q,x):
    ref=pd.read_csv(INC/"replay_base.csv",encoding="utf-8-sig")
    records=[]
    for p in DATES:
        d=load_legs(p);actual=d[unfiltered(d,q)].copy()
        actual["source"]=x.tier[actual.id.to_numpy()]
        actual["number"]=x.rank[actual.id.to_numpy()]
        actual["clock"]=np.where(actual["style"].eq("open"),1,0)
        actual["offset"]=actual["mark"]-actual.signal
        actual["end_uncertain"]=actual.status.isin(["marked","stale"])
        actual["date"]=q.days[actual.signal.to_numpy()]
        actual["symbol"]=q.stocks.symbol.to_numpy()[actual.s.to_numpy()]
        for s in SIDES:
            part=actual[(actual.side==s)&actual.net.notna()]
            old=ref[(ref.side==s)&(ref.period==p)].iloc[0]
            assert len(part)==old.n and abs(part.net.mean()-old.net)<1.e-12
            assert np.all(part.entry==part.signal+1)
            assert np.all(part.offset>=1)
            pp=q.bars["op"][part.s,part.entry]
            last=np.where(part.clock==1,q.bars["op"][part.s,part.mark],q.bars["cl"][part.s,part.mark])
            np.testing.assert_allclose(profit(s,last/pp),part.net,rtol=0,atol=1.e-12)
            records.append(dict(period=p,side=s,n=len(part),dates=part.signal.nunique(),net=part.net.mean(),
                     win=(part.net>1e-12).mean(),marks=part.end_uncertain.sum(),names=part.s.nunique(),
                     missing=int(((actual.side==s)&actual.net.isna()).sum())))
        actual.to_parquet(OUT/("trades_"+p+".parquet"),index=False)
    save(pd.DataFrame(records),"base")
    x.tab().to_parquet(OUT/"alerts.parquet",index=False)
    print("base verified",len(records),flush=True)


def build(q):
    m=data()
    assert np.array_equal(q.days,m.days)
    P=np.lib.format.open_memmap(OUT/"calendar_panel.npy",mode="w+",dtype=DT,shape=(q.T,q.S))
    start=time.monotonic()
    for i in range(0,q.S,128):
        sl=slice(i,i+128)
        v=q.bars[sl];f=q.f[sl]
        status=v["flag"]
        hist=(status&VALID)>0
        last=np.maximum.accumulate(np.where(hist,np.arange(q.T),0),axis=1)
        carry=np.take_along_axis(v["cl"],last,axis=1)
        a=np.zeros(v.shape,DT)
        a["close"]=carry;a["open"]=np.where(hist,v["op"],carry)
        a["flag"]=status;a["valid"]=(f["mask"]&ELIG)>0
        a["barrier"]=np.cumsum((status&BLOCK)>0,axis=1,dtype="i4")
        a["atr"]=np.roll(f["atr"],1,axis=1);a["atr"][:,0]=np.nan
        a["bias"]=f["d"];a["r5"]=f["r5"]
        a["gap"]=np.divide(a["open"],np.roll(carry,1,axis=1),out=np.ones(v.shape),where=np.roll(carry,1,axis=1)>0)-1
        a["gap"][:,0]=np.nan
        a["r20"]=np.divide(carry,np.roll(carry,20,axis=1),out=np.ones(v.shape),where=np.roll(carry,20,axis=1)>0)-1.
        a["r20"][:,:20]=np.nan
        P[:,sl]=a.T
        if i%1024==0:print("calendar",i,round(time.monotonic()-start,1),flush=True)
    P.flush()
    for begin in range(0,q.T,128):
        stop=min(begin+128,q.T)
        P["liq"][begin:stop]=m.bar["amt"][begin:stop]
    P.flush()
    print("calendar built",P.nbytes,flush=True)


if __name__=="__main__":
    q,x=inputs();prepare(q,x);build(q)
