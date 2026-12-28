"""Forward price diagnostic, starting strictly AFTER an executed exit day.

No field in this module enters stock selection, admission, or the sell rules.
Use the exact adjusted execution price, including open fills after blocked orders.
Quotes, raw volume and the reviewed adjustment series all come from local archives.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from frozen import Tape, OUT, VALID, BLOCK, JUMP, FEE, data, save
from pair_data import bit, shock, tradable

HORIZONS=(5,10,20)
BEFORE=20
AFTER=20
CASES=[("003004.SZ","2024-01-23"),("002230.SZ","2015-08-27"),
       ("300125.SZ","2024-01-30"),("002290.SZ","2024-02-01")]
NAMES={"003004.SZ":"声迅股份","002230.SZ":"科大讯飞","300125.SZ":"聆达股份","002290.SZ":"禾盛新材"}


def forward(frame,tape):
    """Never turn a halt into -100%, never shift an endpoint to a different date."""
    s=frame.s.to_numpy(dtype=int)
    t=frame.mark.to_numpy(dtype=int)
    v=tape.bars
    closed=frame.status.eq("closed").to_numpy()
    filled=v[s,t]
    px=np.where(frame["style"].eq("open"),filled["op"],filled["cl"])
    op=v["op"][s,frame.entry.to_numpy(dtype=int)]
    assert (px[closed]>0).all() and (((filled["flag"]&VALID)!=0)|~closed).all()
    net=np.where(frame.side.eq(1),px/op*(1.-FEE)/(1.+FEE)-1.,(1.-FEE)-(1.+FEE)*px/op)
    np.testing.assert_allclose(net[closed],frame.net.to_numpy()[closed],atol=1.e-10,rtol=0)
    n=len(tape.days)
    jumps=frame.jump.to_numpy().astype(bool).copy()
    isolated=np.zeros(len(frame),dtype=bool)
    missing=np.zeros(len(frame),dtype=int)
    report=pd.DataFrame(index=frame.index)
    for j in range(1,AFTER+1):
        index=t+j
        avail=closed&(index<n)
        row=v[s,np.minimum(index,n-1)]
        flag=row["flag"]
        jumps|=avail&((flag&JUMP)!=0)
        isolated|=avail&((flag&BLOCK)!=0)
        missing+=avail&((flag&VALID)==0)
        if j not in HORIZONS:continue
        ok=avail&~isolated&((flag&VALID)!=0)
        report[f"f{j}"]=np.divide(row["cl"],px,where=ok,out=np.full(len(t),np.nan))-1.
        report[f"state{j}"]=np.select([~closed,~avail,isolated,~ok],["未平仓","未到期","复权隔离","终点缺报价"],default="已计价")
        report[f"gaps{j}"]=missing.copy()
        report[f"jump{j}"]=jumps.copy()
    return report


def raw_map():
    folder=OUT.parent/"all_ashare_20261129"
    sources=pd.read_csv(folder/"universe.csv")
    return {row.symbol:OUT.parents[1]/"tdx_data"/row.source for row in sources.itertuples()}


def rawread(filename):
    frame=pq.ParquetFile(filename).read(columns=["datetime","open","high","low","close","volume"],use_threads=False).to_pandas()
    frame=frame.set_index("datetime").sort_index()
    assert frame.index.is_unique
    return frame


def screen_info(m,s,t):
    a=m.bar[t]
    dip=bit(a,22)
    selected=dip&tradable(a)&~shock(a)
    ranked=np.flatnonzero(selected)
    order=ranked[np.argsort(a["d"][ranked],kind="stable")]
    i=int(np.flatnonzero(order==s)[0])+1
    info=dict(discount=float(a["d"][s]),vol_ratio=float(a["vol"][s]),universe=int(a["valid"].sum()),
       discount_share=float(dip.sum()/a["valid"].sum()),atr_share=float(bit(a,30).sum()/a["valid"].sum()),
       rank=i,count=len(order),cutoff=int(np.ceil(len(order)*.20)))
    assert info["discount_share"]>=.2 and info["atr_share"]>=.1 and i<=info["cutoff"]
    return info


def one_case(tape,m,r,filename):
    s=int(r.s);e=int(r.entry);end=int(r.mark)
    q=tape.bars[s]
    idx=np.arange(e-BEFORE,end+AFTER+1)
    raw=rawread(filename).reindex(pd.to_datetime(tape.days[idx]))
    u=m.bar[idx,s]
    live=(q["flag"][idx]&VALID)>0
    assert np.array_equal(raw.volume.fillna(0).to_numpy()>0,live)
    scale=q["cl"][idx][live]/u["px"][live]
    assert np.allclose(scale,scale[0],rtol=0,atol=1.e-7),"Choose one common price unit"
    original_prices=raw.loc[live,["open","high","low","close"]].to_numpy(float)
    check=np.stack([u[k][live] for k in ("o","h","l","c")],axis=1)
    check*=u["px"][live,None]/u["c"][live,None]
    np.testing.assert_allclose(original_prices,check,rtol=1e-6,atol=.0001)
    assert (original_prices[:,1]>=original_prices.max(1)-1e-8).all()
    assert (original_prices[:,2]<=original_prices.min(1)+1e-8).all()
    assert not np.any(q["flag"][idx]&BLOCK)
    assert e==r.signal+1 and r.status=="closed" and r.wait==0
    signal=screen_info(m,s,e-1)
    buy=float(m.bar[e,s]["op"])
    sell=float(m.bar[end,s]["op" if r.style=="open" else "px"])
    assert abs(sell/buy*.999/1.001-1.-r.net)<1.e-9
    goal=buy*1.001/.999
    check_day=e+28
    close29=float(m.bar[check_day,s]["px"])
    action="到期退出"
    if close29>goal:
        assert not r.extend and end==e+29 and r.style=="close" and r.reason=="time"
        action="第 30 日收盘卖出"
    else:
        assert r.extend
        q0=np.flatnonzero((m.bar["px"][e+29:e+49,s]>=goal)&((q["flag"][e+29:e+49]&VALID)>0))
        if len(q0):
            assert r.reason=="guard" and end==e+30+int(q0[0]) and r.style=="open"
            action="回本后次日开盘卖出"
        else:
            assert r.reason=="time" and end==e+49 and r.style=="close"
            action="第 50 日收盘卖出"
    data_rows=[]
    for j,(_,v) in enumerate(raw.iterrows()):
        now=idx[j]
        bar=dict(date=tape.days[now],number=int(now-e+1),quote=bool(live[j]))
        if live[j]:
            bar.update(o=float(v.open),h=float(v.high),l=float(v.low),c=float(v.close),
                       vol=int(v.volume),ema=float(v.close/(1+float(u[j]["d"]))))
        data_rows.append(bar)
    tail=raw.iloc[-AFTER:]
    high=tail.high.max()
    low=tail.low.min()
    after=[]
    for h in HORIZONS:
        price=float(tail.close.iat[h-1])
        assert abs(price/sell-1-getattr(r,"f"+str(h)))<1.e-9
        after.append(dict(day=h,date=tape.days[end+h],price=price,change=price/sell-1))
    return dict(symbol=r.symbol,name=NAMES[r.symbol],action=action,entry=tape.days[e],
       signal=tape.days[e-1],exdate=tape.days[end],exit_style=r.style,
       entryPrice=buy,exitPrice=sell,net=float(r.net),breakeven=goal,decision=tape.days[check_day],
       decisionClose=close29,high=float(high),highDate=str(tail.high.idxmax().date()),
       low=float(low),lowDate=str(tail.low.idxmin().date()),lowMove=float(low/sell-1),
       highMove=float(high/sell-1),buy=BEFORE,sale=int(end-e+BEFORE),post=after,info=signal,
       quoteCount=int(live.sum()),bars=data_rows)


def cases(tape,d):
    m=data()
    raw=raw_map()
    recs=[]
    for sym,day in CASES:
        part=d[d.symbol.eq(sym)&d.signal_date.eq(day)&d.key.eq("r30_50")]
        assert len(part)==1
        c=one_case(tape,m,next(part.itertuples()),raw[sym])
        print(sym,day,c["action"],c["exitPrice"],"post",[(x["day"],round(100*x["change"],2)) for x in c["post"]],flush=True)
        recs.append(c)
    folder=OUT/"candles"
    folder.mkdir(exist_ok=True)
    (folder/"examples.json").write_text(json.dumps(recs,ensure_ascii=False,allow_nan=False),encoding="utf8")


def summary(d,tape):
    tags=[]
    clean=(tape.symbols.metadata.to_numpy()[d.s])
    for key,part in d.groupby("key"):
        a=part[part.status=="closed"]
        for h in HORIZONS:
            v=a[a["f"+str(h)].notna()]
            easy=clean[v.index]&~v[f"jump{h}"]&(v[f"gaps{h}"]==0)
            for mode,f in [("all",v),("clean",v[easy]),("joint",v[v[["f5","f10","f20"]].notna().all(axis=1)])]:
                z=f[f"f{h}"]
                dist=a[f"state{h}"].value_counts()
                tags.append(dict(key=key,side=int(part.side.iat[0]),scope=mode,h=h,closed=len(a),trades=len(f),
                  exits=f.mark.nunique(),stocks=f.s.nunique(),not_mature=int(dist.get("未到期",0)),
                  missing=int(dist.get("终点缺报价",0)),isolated=int(dist.get("复权隔离",0)),
                  net=f.net.mean(),price=z.mean(),median=z.median(),up=(z>1e-9).mean(),down=(z< -1.e-9).mean(),
                  flat=(z.abs()<=1.e-9).mean(),down10=(z<=-.10).mean(),up10=(z>=.10).mean(),
                  by_date=z.groupby(f.mark).mean().mean(),by_name=z.groupby(f.s).mean().mean()))
    a=pd.DataFrame(tags)
    save(a,"post_exit")
    detail=split_exits(d)
    save(detail,"post_reason")
    print(a.query("scope=='all' & key in ['r30_50','L20','L30','recover0_60']")[[
      "key","h","closed","trades","exits","price","median","up","down","by_date"]].round(5).to_string(index=False))


def split_exits(d):
    # Group by the pre-existing reason, before looking at subsequent returns.
    completed=d.loc[d.status=="closed"].copy()
    completed["source"]=np.where((completed.reason=="time")&completed.extend,"extended_time",completed.reason)
    out=[]
    for (key,source),g in completed.groupby(["key","source"]):
        for h in HORIZONS:
            price=g[f"f{h}"].dropna()
            if not len(price):continue
            out.append(dict(key=key,source=source,h=h,closed=len(g),n=len(price),
                pnl=float(g.loc[price.index,"net"].mean()),mean=price.mean(),
                median=price.median(),up=(price>1.e-9).mean(),down=(price<-1.e-9).mean(),
                by_date=price.groupby(g.loc[price.index,"mark"]).mean().mean()))
    counts=pd.DataFrame(out)
    for h in HORIZONS:
        assert counts.loc[counts.h==h,"n"].sum()==completed[f"f{h}"].notna().sum()
    return counts


def main():
    from bundle_data import KEYS
    tape=Tape()
    frame=pd.read_parquet(OUT/"risk_details.parquet",filters=[("key","in",KEYS)]).reset_index(drop=True)
    x=frame.join(forward(frame,tape))
    x["symbol"]=tape.symbols.symbol.to_numpy()[x.s]
    x["signal_date"]=tape.days[x.signal]
    x["exit_date"]=tape.days[x.mark]
    x.to_parquet(OUT/"after_exit.parquet",index=False)
    summary(x,tape)
    cases(tape,x)


if __name__=="__main__":main()
