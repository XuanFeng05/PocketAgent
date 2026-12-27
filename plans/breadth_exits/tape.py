"""Rebuild and verify the frozen observation set. Never choose entries using exit outcomes."""
from pathlib import Path
import sys,json,hashlib
from functools import lru_cache
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"breadth_entries"))
from archive import np,pd,Market,OUT as ENTRY,bit,library,WALLET,COST
from engine import executable,dates,shock
from market import market,anchors
from dense import picks
from risk import horizon,drawdown

OUT=ENTRY.parent/"breadth_exits_20261127"
H=20
DIGEST="051a8cf505d01f8af8475cb264ea1183a33449165dfaa58014bad6330c61efc7"


def original():
    d=pd.read_csv(ENTRY/"members.csv")
    encoded=d[["period","date","symbol","rank","entry","initial","mark"]].to_csv(
                    index=False,float_format="%.4f",lineterminator="\n")
    assert hashlib.sha256(encoded.encode()).hexdigest()==DIGEST
    return d


def ema_start(d,m):
    # EMA13 isn't needed by the entry screen, so warm it up from the same panel.
    # EMA26 is computed independently and checked against the recorded daily state.
    a,b=library().panels
    shorter=pd.read_csv(WALLET/"sources.csv").set_index("symbol").shorter.to_dict()
    ans=np.zeros((len(d),2))
    for (symbol,period),index in d.groupby(["symbol","period"],sort=False).groups.items():
        p=b if period=="full" and shorter[symbol] else a
        j=p.ids[symbol]
        ok=p.arr["volume"][j]>0
        c=pd.Series(p.arr["close"][j][ok],index=p.dates[ok])
        take=pd.to_datetime(d.loc[index,"date"])
        for k,n in enumerate([13,26]):
            ans[index,k]=c.ewm(span=n,adjust=False).mean().loc[take].to_numpy()
    assert np.isfinite(ans).all()
    return ans.T


def limit_fields(raw,m,t,ids):
    width=np.where(m.star[ids][None,:] | (m.gem[ids][None,:]&
           (m.days[t+1:t+H+1,None]>="2020-08-24")),.2,.1)
    op=raw["op"]
    ref=op/(1+raw["gap"])
    limit=np.floor(ref*(1-width)*100+.5000001)/100
    stress=np.floor(ref*.95*100+.5000001)/100
    return limit,stress


def build():
    d=original()
    OUT.mkdir(parents=True,exist_ok=True)
    m=Market();c=market(m)
    code={s:i for i,s in enumerate(m.names)}
    d["s"]=d.symbol.map(code)
    d["t"]=m.dates.get_indexer(pd.to_datetime(d.date))
    assert d.t.ge(0).all() and not d.duplicated(["date","symbol"]).any()
    d["event"]=pd.factorize(d.date,sort=False)[0]
    assert (np.diff(d.event)>=0).all()
    grouped=d.groupby("event",sort=False)
    assert grouped.ngroups==79
    starts={p:anchors(c,*dates(m,p),20,0,"dual") for p in ("full","old","recent","early","middle","late")}
    assert set(d.t)==set(starts["full"]+starts["old"])
    e13,e26=ema_start(d,m)
    fields="o h l c tick limit strict rawscale ema13 ema26 rsi".split()
    maskfields="quoted blocked hot upper negative2 negative13".split()
    buf={v:np.zeros((H,len(d)),dtype=np.float64) for v in fields}
    buf.update({v:np.zeros((H,len(d)),bool) for v in maskfields})
    buf["B"]=np.zeros((H+1,len(d)))
    for name in ["active","terminal","signal_atr","entry_q","original_mean","signal_low","pclose"]:
        buf[name]=np.zeros(len(d),dtype=bool if name in ("active","terminal") else float)
    event_rows=[]
    for event,group in grouped:
        t=int(group.t.iat[0]);ix=group.index.to_numpy()
        ids=group.s.to_numpy(int)
        assert np.array_equal(np.sort(ids),np.flatnonzero(picks(m,t)["discount_q"]))
        q=m.bar[t+1:t+H+1,ids]
        base=m.bar[t,ids]
        live=executable(m,t+1)[ids]
        assert np.array_equal(live,group.initial.notna().to_numpy())
        assert np.array_equal(q[0]["op"][live],group.initial.to_numpy()[live])
        assert np.all(group.entry==m.days[t+1]) and np.all(group.mark==m.days[t+H])
        entry=np.where(live,q[0]["o"],1.)
        obs=q["op"]>0
        unit=np.divide(q["o"],q["op"],where=obs,out=np.ones((H,len(ix))))/entry
        floor,strict_floor=limit_fields(q,m,t,ids)
        buf["limit"][:,ix]=floor*unit
        buf["strict"][:,ix]=strict_floor*unit
        buf["tick"][:,ix]=unit*.01
        buf["rawscale"][:,ix]=unit
        buf["quoted"][:,ix]=obs
        buf["blocked"][:,ix]=np.maximum.accumulate(q["blocked"],axis=0)>0
        buf["active"][ix]=live
        buf["terminal"][ix]=live&obs[-1]&~buf["blocked"][-1,ix]
        assert np.array_equal(buf["terminal"][ix],group.status.eq("priced").to_numpy())
        for k in ("o","h","l","c"):buf[k][:,ix]=q[k]/entry
        buf["signal_atr"][ix]=base["atr"]*base["c"]/entry
        buf["original_mean"][ix]=e26[ix]/entry
        buf["entry_q"][ix]=entry
        buf["signal_low"][ix]=base["l"]/entry
        buf["pclose"][ix]=base["c"]/entry
        assert np.allclose(base["c"]/e26[ix]-1,base["d"],atol=1e-6,rtol=0)
        assert np.allclose(base["atr"]*base["px"],group.atr14,atol=1e-4,rtol=1e-6)
        for n,seed in [(13,e13[ix]),(26,e26[ix])]:
            z=seed/entry
            for i in range(H):
                z=np.where(obs[i],z+2*(q["c"][i]/entry-z)/(n+1),z)
                buf[f"ema{n}"][i,ix]=z
        buf["B"][:,ix]=c.b.iloc[t:t+1+H].to_numpy()[:,None]
        buf["negative2"][:,ix]=bit(q,38)
        buf["negative13"][:,ix]=bit(q,48)
        buf["hot"][:,ix]=shock(q)
        buf["upper"][:,ix]=bit(q,72)
        buf["rsi"][:,ix]=q["rsi"]
        buf["rsi"][:,ix]=np.nan_to_num(buf["rsi"][:,ix],nan=50.)
        event_rows.append(dict(event=event,date=m.days[t],entry=m.days[t+1],mark=m.days[t+H],
          period=group.period.iat[0],t=t,n=len(ids),active=int(live.sum()),marked=int(buf["terminal"][ix].sum()),
          b=c.b.iat[t],a=c.a.iat[t],**{f"is_{k}":t in v for k,v in starts.items()}))
    assert np.all(buf["signal_atr"][buf["active"]]>0)
    assert np.isfinite(buf["signal_atr"]).all()
    for k in fields:assert np.isfinite(buf[k]).all(),k
    # No filling future missing quotes with a later close.
    last=np.ones(len(d))
    mark=np.empty_like(buf["c"])
    for i in range(H):
        last=np.where(buf["quoted"][i],buf["c"][i],last)
        mark[i]=np.where(buf["blocked"][i],0.,last)
    buf["valuation"]=mark
    buf["event"]=d.event.to_numpy()
    buf["s"]=d.s.to_numpy()
    buf["dates"]=np.array([m.days[t+1:t+H+1] for t in d.t.unique()])
    buf["archive_cutoff"]=m.days[-1]
    buf["buy_hash"]=np.array(DIGEST)
    np.savez(OUT/"tape.npz",**buf)
    d.to_csv(OUT/"locked.csv",index=False,encoding="utf-8-sig")
    ef=pd.DataFrame(event_rows)
    ef.to_csv(OUT/"events.csv",index=False)
    print(ef.groupby("period")[["n","active","marked"]].sum())
    print(ef.filter(regex="^is_").sum())


def tape():
    with np.load(OUT/"tape.npz",allow_pickle=False) as z:
        arrays={k:z[k] for k in z.files}
    assert str(arrays["buy_hash"])==DIGEST
    return arrays


if __name__=="__main__":build()
