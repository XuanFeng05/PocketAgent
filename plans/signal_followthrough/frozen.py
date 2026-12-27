"""Construct original-application clocks and per-trade technical paths from local data only."""
from pathlib import Path
import sys, json, time
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"signal_pairs"))
from pair_data import (Tape, OUT as PAIR, BEAR, SOURCE, np, pd, data, bit, BUY, SELL, BUY_C, SELL_C,
    SHORT_OK, VALID, BLOCK, JUMP, LONG, SHORT, NORMAL, HOT, FEE)
from pair_engine import profit

OUT=PAIR.parent/"signal_followthrough_20261127"
N=60
MODES={1:"long",-1:"short"}
PERIODS=["early","middle","late","full","recent","old"]


def save(a,name):
    OUT.mkdir(parents=True,exist_ok=True)
    a.to_csv(OUT/(name+".csv"),encoding="utf-8-sig",index=False)


def read(name):
    return pd.read_csv(OUT/(name+".csv"),encoding="utf-8-sig")


def doc(name,item):
    (OUT/(name+".json")).write_text(json.dumps(item,ensure_ascii=False,allow_nan=False,indent=2),encoding="utf8")


def history(tape):
    # Long and short have independent reference clocks. Recheck against their joint switch.
    core=pd.read_parquet(PAIR/"legs.parquet",filters=[
        ("period","in",["old","full"]),("rule","in",["cap20","cap60"]),("mode","!=","switch")])
    select=core[(core.rule=="cap20")==(core.side==1)].copy()
    other=pd.read_parquet(PAIR/"variants.parquet",filters=[
        ("period","in",["old","full"]),("rule","==","asym"),("mode","!=","switch")])
    def sort(x):return x.sort_values(["entry","s","side"]).reset_index(drop=True)
    x,y=sort(select),sort(other)
    pd.testing.assert_frame_equal(x.drop(columns="rule"),y.drop(columns="rule"),check_dtype=False)
    x["uid"]=np.arange(len(x))
    x["date"]=tape.days[x.signal]
    x["opening"]=tape.days[x.entry]
    x["symbol"]=tape.symbols.symbol.to_numpy()[x.s]
    x["name"]=tape.symbols.name.fillna("").to_numpy()[x.s]
    x["board"]=tape.symbols.board.to_numpy()[x.s]
    x["metadata"]=tape.symbols.metadata.to_numpy()[x.s].astype(bool)
    return x


def direct(tape,market,signals,symbols,h=N):
    """Return observations in order, column 0 being the signal, column 1 the opening day."""
    ix=signals[:,None]+np.arange(h+1)
    ids=symbols[:,None]
    v=tape.bars[ids,ix]
    p=v["op"][:,[1]]
    assert (p>0).all()
    q=(v["flag"]&VALID)!=0
    assert q[:,0].all() and q[:,1].all()
    z={"s":symbols,"t":signals,"price":p[:,0],"q":q,"flags":v["flag"],"sig":v["signal"]}
    z["o"]=np.where(q,v["op"]/p,np.nan)
    z["c"]=np.where(q,v["cl"]/p,np.nan)
    z["close"]=np.where(q,z["c"],0.)
    last=np.ones(len(signals))
    for u in range(h+1):
        last=np.where(q[:,u],z["c"][:,u],last)
        z["close"][:,u]=last
    z["pass"]=(z["flags"]&SHORT_OK)!=0
    fields="d z atr vol amt rsi move r5 r20 r60 px h l upper".split()
    for f in fields:z[f]=np.empty(ix.shape,dtype="f8")
    z["bits"]=np.empty((*ix.shape,13),dtype="u1")
    z["ceiling"]=np.empty(ix.shape,dtype="f8")
    from reviewed_actions import Adjustments
    adjust=Adjustments(market)
    # Keep the original technical inputs fixed. Compute excursions on the reviewed scale.
    for k in range(0,len(symbols),850):
        sl=slice(k,k+850)
        a=market.bar[ix[sl],ids[sl]]
        for f in fields[:-3]:z[f][sl]=a[f]
        scale=np.divide(z["c"][sl],a["c"],out=np.zeros_like(a["c"]),where=q[sl])
        z["h"][sl]=np.where(q[sl],a["h"]*scale,np.nan)
        z["l"][sl]=np.where(q[sl],a["l"]*scale,np.nan)
        width=np.where(market.star[ids[sl]]|(market.gem[ids[sl]]&(market.days[ix[sl]]>="2020-08-24")),.20,.10)
        dates_now=ix[sl]
        step=adjust(np.maximum(dates_now-1,0),ids[sl])/adjust(dates_now,ids[sl])
        limit=np.floor(a["op"]/(1.+a["gap"])*(1.+width)*step*100+.5000001)/100
        z["ceiling"][sl]=limit*scale
        z["upper"][sl]=(a["px"]>=limit-1.e-7)&q[sl]
        z["bits"][sl]=a["flags"]
    assert np.all(np.isnan(z["h"])|(z["h"]>=np.maximum(z["c"],z["o"])-1e-6))
    assert np.all(np.isnan(z["l"])|(z["l"]<=np.minimum(z["c"],z["o"])+1e-6))
    return z


def emas(tape,signals,symbols,n):
    """Update only on quoted sessions, restarting after a quarantined price basis."""
    answer=np.zeros((len(signals),n+1))
    groups=pd.DataFrame(dict(s=symbols)).groupby("s").indices
    for s,idx in groups.items():
        b=tape.bars[s]
        ok=(b["flag"]&VALID)!=0
        inp=np.where(ok,b["cl"],np.nan)
        start=0
        ema=np.empty(len(inp))
        reset=(b["flag"]&BLOCK)!=0
        ends=np.flatnonzero(reset&~np.r_[reset[1:],False])+1
        for stop in np.r_[ends,len(inp)]:
            if start<stop:
                ema[start:stop]=pd.Series(inp[start:stop]).ewm(span=13,adjust=False,ignore_na=True).mean()
            start=stop
        ix=signals[idx,None]+np.arange(n+1)
        answer[idx]=ema[ix]/b["op"][signals[idx]+1,None]
    return answer


def landscape():
    a=pd.read_csv(SOURCE/"calendar.csv")
    b=pd.read_csv(BEAR/"calendar.csv")
    assert a.date.equals(b.date)
    d=pd.DataFrame(dict(date=a.date,hot=b.b,up=a.inc,panic=a.b,three=a.a,extreme=a.panic,
        breadth=1-a.below,median=a["median"],market=a.ret))
    for h in [5,10,20]:
        d[f"m{h}"]=(1.+d.market).rolling(h).apply(np.prod,raw=True)-1
    d["sigma"]=d.market.rolling(20).std()
    d["hot5"]=d.hot.rolling(5).max()
    d["panic5"]=d.panic.rolling(5).max()
    d["panic20"]=d.panic.rolling(20).max()
    d["prior_hot20"]=d.hot.rolling(20).max()
    d["sigma75"]=d.sigma.shift(1).rolling(250,min_periods=60).quantile(.75)
    return d


class Batch:
    def __init__(self,df,arr,mc,side):
        self.df=df.reset_index(drop=True)
        self.data=arr
        self.side=side
        self.mc=mc
        self.n=len(df)
        self.x=arr["t"][:,None]+np.arange(arr["c"].shape[1])
        self.sign=self.data["sig"]
        self.opp=(self.sign&(SHORT if side==1 else LONG))>0
        self.opp[:,0]=False
    def __getitem__(self,k):return self.data[k]
    def factor(self,i):return (self["bits"][:,:,i//8]&(1<<(i%8)))!=0
    def env(self,k,day):return self.mc[k].to_numpy()[self.x[:,day]]
    def period(self,tape,name):
        lo,hi=tape.periods[name]
        return (self["t"]>=lo)&(self["t"]+N<hi)
    def subset(self,keep):
        return Batch(self.df[keep],{k:v[keep] for k,v in self.data.items()},self.mc,self.side)


def load_batch(side):
    with np.load(OUT/(MODES[side]+".npz")) as source:
        a={k:source[k] for k in source.files}
    df=pd.read_parquet(OUT/"fixed.parquet",filters=[("side","==",side)])
    return Batch(df,a,read("market"),side)


def make():
    t0=time.monotonic()
    tape=Tape();m=data()
    ledger=history(tape)
    OUT.mkdir(exist_ok=True,parents=True)
    save(landscape(),"market")
    items=[];sums=[]
    for side in [1,-1]:
        d=ledger[ledger.side==side].copy()
        limit=np.where(d.period=="old",tape.periods["old"][1],tape.periods["full"][1])
        d=d[d.signal+N<limit]
        t=d.signal.to_numpy(dtype=int);s=d.s.to_numpy(dtype=int)
        bars=tape.bars[s[:,None],t[:,None]+np.arange(1,N+1)]
        bad=((bars["flag"]&BLOCK)>0).any(axis=1)
        d["quarantine"]=bad
        d["jump60"]=((bars["flag"]&JUMP)>0).any(axis=1)
        d["quoted60"]=(bars["flag"][:,-1]&VALID)>0
        for era,g in d.groupby("period"):
            sums.append(dict(side=side,period=era,entered=int(((ledger.side==side)&(ledger.period==era)).sum()),
                available=len(g),isolated=int(g.quarantine.sum()),unquoted=int((~g.quoted60).sum()),
                selected=int((~g.quarantine).sum())))
        d=d[~bad].reset_index(drop=True)
        a=direct(tape,m,t[~bad],s[~bad])
        prev=a["t"][:,None]-np.arange(1,6)
        a["prior5"]=(((tape.bars["signal"][a["s"][:,None],np.maximum(0,prev)]&SHORT)!=0)&(prev>=0)).sum(1)
        a["ema13"]=emas(tape,a["t"],a["s"],N)
        assert np.array_equal(a["t"],d.signal)
        assert (a["flags"][:,1]&(BUY if side==1 else SELL)).all()
        np.savez(OUT/(MODES[side]+".npz"),**a)
        items.append(d)
        print(MODES[side],len(d),round(time.monotonic()-t0,1),flush=True)
        del a,bars
    ledger.to_parquet(OUT/"original.parquet",index=False)
    pd.concat(items,ignore_index=True).to_parquet(OUT/"fixed.parquet",index=False)
    save(pd.DataFrame(sums),"sample")
    print(pd.DataFrame(sums).to_string(index=False))


if __name__=="__main__":make()
