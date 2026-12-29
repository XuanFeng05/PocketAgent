"""Build local stock packs. All data files go only to the ignored report directory."""
import base64,zlib
from selection import lookup
from recovery_audit import *
from skill_model import centered,bounds
PACK=OUT/"ticker"
WIDTH=24
BAR=np.dtype([(key,"<f4") for key in ("o","h","l","c","ema","score","nav")]+[("flags","<u2")])
PICKS=("002230.SZ","002290.SZ")


def number(x,p=6):
    return round(float(x),p) if np.isfinite(x) else None


def encode(x):
    return base64.b64encode(zlib.compress(x.tobytes(),3)).decode("ascii")


def json_safe(x):
    return json.dumps(x,ensure_ascii=False,separators=(",",":"),allow_nan=False).replace("<","\\u003c")


def contribution(q,f):
    """Group each feature's linear and squared contribution before ranking."""
    start,offset,stock,good=bounds(q)
    x=load("quantiles");coef=load("coeff");pred=load("scores")
    top=np.zeros((len(f),4),np.int16);value=np.zeros_like(top,float)
    for t,rows in f.groupby("signal"):
        i,j=offset[t-start:t-start+2]
        ids=np.flatnonzero(good[i:j])+i
        pos=np.searchsorted(stock[ids],rows.s.to_numpy())
        assert np.array_equal(stock[ids[pos]],rows.s)
        u=centered(x[ids])[pos]*coef[q.years[t]-2019,:,2]
        z=u[:,:len(TAGS)]+u[:,len(TAGS):]
        np.testing.assert_allclose(z.sum(1),pred["value"][ids[pos],2],atol=1.e-7)
        take=np.argsort(z,axis=1)[:,[0,1,2,-1]]
        top[rows.index]=take;value[rows.index]=np.take_along_axis(z,take,axis=1)
    return top,value


def events(q,p,begin):
    f=pd.read_parquet(OUT/"recovery_intervals.parquet").reset_index(drop=True)
    top,values=contribution(q,f)
    rows={}
    prices=[]
    for h in HORIZONS:
        end=f.sold.to_numpy()+h-1
        s=f.s.to_numpy();t=np.minimum(end,q.T-1)
        can=(end<q.T)&((p["flag"][t,s]&VALID)>0)
        prices.append(np.where(can,p["close"][t,s]/f.exit_price.to_numpy()-1,np.nan))
    a=f.copy()
    for k,h in enumerate(HORIZONS):a["after_sale_"+str(h)]=prices[k]
    save(a[a.symbol.isin(PICKS)],"focus_windows")
    for r in f.itertuples():
        i=r.Index
        analysis=[[int(t),number(v*100,3)] for t,v in zip(top[i],values[i])]
        rows.setdefault(r.s,[]).append(dict(sig=r.signal-begin,out=r.sold-begin,back=r.back-begin if r.closed else None,
            initial=bool(r.initial),sale=number(r.exit_price),repurchase=number(r.in_price),days=r.span,
            change=number(r.change),shares=number(r.share_ratio-1),score=number(r.sell_rank),renew=number(r.buy_rank),
            after=[number(x[i]) for x in prices],forward=[number(getattr(r,"r"+str(h))) for h in HORIZONS],
            market=number(r.m20),drivers=analysis))
    return rows


def array(q,p,h,nav,ids,which,first,begin):
    lo,hi=q.span("test")
    x=p[begin:,ids].T.copy();n=len(ids)
    bands=np.load(TURNS/"ranges.npy",mmap_mode="r")[ids,begin:]
    b=np.zeros((n,q.T-begin),BAR)
    b["o"]=x["open"];b["c"]=x["close"]
    b["h"]=np.maximum(np.maximum(b["o"],b["c"]),bands[:,:,1])
    b["l"]=np.minimum(np.minimum(b["o"],b["c"]),bands[:,:,0])
    b["ema"]=safe(x["close"],1.+x["bias"])
    b["flags"]=x["flag"]
    bad=(x["flag"]&VALID)==0
    for k in ("o","h","l","c","ema"):b[k][bad]=np.nan
    b["score"][:]=np.nan;b["nav"][:]=np.nan
    b["score"][:,lo-begin:]=h[:,ids,2].T
    b["nav"][:,lo+1-begin:]=nav[:,which].T
    b["nav"][np.arange(begin,q.T)[None,:]<first[:,None]]=np.nan
    return b


def build():
    q=Study();p=panel();h=load("history")
    lo,hi=q.span("test");begin=lo-60
    records=events(q,p,begin);names=load("risk_names")
    nav=load("risk_nav")
    assert nav.shape==(hi-lo-1,len(names))
    pack={};catalog=[];inline={};sample=0
    data=pd.read_parquet(OUT/"reentry_long.parquet")
    main=data[data.rule=="middle"].set_index("s")
    extra=pd.read_parquet(OUT/"continuous.parquet",filters=[("rule","=","C_buy")])
    options=pd.concat([data[data.rule.isin(["hold","C_avoid","middle"])],extra])
    options=options.set_index(["s","rule"])
    assert np.array_equal(np.sort(main.index),names)
    PACK.mkdir(exist_ok=True)
    absent=read("continuous_quarantine")
    excluded=set(absent.s.tolist())
    for row in q.stocks.itertuples():
        catalog.append([row.symbol,str(row.name) if pd.notna(row.name) else "",1 if row.s in main.index else -1 if row.s in excluded else 0])
    for base in range(0,q.S,WIDTH):
        which=np.flatnonzero((names>=base)&(names<base+WIDTH));ids=names[which]
        first=main.loc[ids,"first"].to_numpy()
        tape=array(q,p,h,nav,ids,which,first,begin)
        chunk={}
        for k,s in enumerate(ids):
            s=int(s);stock=main.loc[s];choices={}
            for rule in ["hold","C_buy","C_avoid","middle"]:
                r=options.loc[(s,rule)]
                choices[rule]=[number(x) for x in (r.annual,r.dd,r.exposure,r.ret)]
            v=records.get(s,[])
            assert sum(not z["initial"] for z in v)==stock.sells
            assert bool(stock.held)==(not v or v[-1]["back"] is not None)
            np.testing.assert_allclose(tape["nav"][k,-1],stock.ret+1,rtol=1.e-6)
            alerts=spaced(np.flatnonzero(h[stock["first"]-1-lo:hi-1-lo,s,2]<=.1)+stock["first"]-1)
            cooling=max(0,alerts[-1]+20-(hi-1)) if alerts else 0
            item=dict(start=int(first[k]-begin),years=number(stock.years,2),metrics=choices,
                held=bool(stock.held),last_quote=bool(stock.quote_end),last_free=bool(stock.open_end),
                cool=cooling,events=v,candles=encode(tape[k]))
            if stock.symbol in PICKS:inline[s]=item
            chunk[s]=item
        (PACK/(str(base//WIDTH)+".js")).write_text("window.stockPiece("+json_safe(chunk)+");",encoding="utf8")
        sample+=len(chunk)
        if base%960==0:print("prepared",sample,flush=True)
    info=dict(dates=q.days[begin:].tolist(),start=lo-begin,step=BAR.itemsize,width=WIDTH,
               labels=GLOSS,count=len(names),catalog=catalog)
    dump("catalog",info);dump("inline",inline)
    print("tickers",sample,"events",sum(map(len,records.values())),"bytes",sum(p.stat().st_size for p in PACK.glob("*.js")))


if __name__=="__main__":build()
