"""Compare the candidate with both the weak leg and an unconditional same-day buy."""
from force_bench import *
from prompts import throttle
from landmarks import Frame
from pairing import load_sets


def roll(t,y,n):
    net=(1+y)*.999/1.001-1.
    series=(None,y,y>1.e-12,net,net>1.e-12)
    return np.stack([np.bincount(t,weights=v,minlength=n) for v in series],axis=1)


def main():
    q=Study();ev=events();b=bench()
    market=np.load(EFI/"daily_code.npy",mmap_mode="r")
    d=pd.read_parquet(OUT/"probes.parquet",filters=[("side","==",1),("window","==",20),
                  ("reclaim","==",True)]).sort_values(["s","t"])
    loc=d.index0.to_numpy()
    x=ev[loc]
    z=x["s"].astype("i4")*q.T+x["t"]
    assert (np.diff(z)>0).all()
    old=load_sets(True,longer=True)["balanced"][0]
    overlaps=np.isin(z,old)
    meta_ok=q.stocks.metadata.to_numpy()[x["s"]]
    rows=[];claims=[];piv=[];calendars=[];events_out=[]
    for period in ERAS:
        lo,hi=q.span(period)
        in_span=(x["t"]>=lo)&(x["t"]<hi)
        f=Frame(q,period,1)
        for name in ("ef13","ef2","dp13","dp2"):
            tag=d[name].to_numpy();base=tag==1
            raw=base&in_span
            info=f.score(z[raw])
            piv.append(dict(period=period,key=name,subset="yes",**info))
            piv.append(dict(period=period,key=name,subset="no",**f.score(z[(tag==0)&in_span])))
            if name in ("ef13","ef2") and period=="full":
                vals=z[raw];r=d[raw]
                table=pd.DataFrame({"证券":q.stocks.symbol.to_numpy()[vals//q.T],
                  "名称":q.stocks.name.to_numpy()[vals//q.T],"指标":name.upper().replace("EF","EFI"),
                  "前低日":q.days[r.p.to_numpy()],"信号日":q.days[vals%q.T],
                  "最低下破比例":r.breach.to_numpy(),"中间反弹幅度":r.rally.to_numpy(),
                  "收盘收回幅度":r.distance.to_numpy(),"同日已有原买点":overlaps[raw]})
                can=np.zeros(len(vals),bool);ok=vals%q.T+1<hi
                can[ok]=q.traded(vals[ok],1)
                table["次开可买"]=can
                table["次开价"]=np.where(can,q.flat["op"][np.minimum(vals+1,len(q.flat)-1)],np.nan)
                for j,h in enumerate(H):
                    view=x[raw]
                    table[f"第{h}日股价涨跌幅"]=np.where(clock(view,1,j,hi),view["ret"][:,j],np.nan)
                events_out.append(table)
            for j,h in enumerate(H):
                n=hi-lo-h
                pool=market[j,0,lo:hi-h,:,:,:5].sum(axis=(1,2))
                live=(x["t"]>=lo)&clock(x,1,j,hi)
                t=x["t"]-lo;y=x["ret"][:,j]
                peer=live&(tag==0)
                alt=roll(t[peer],y[peer],n)
                keep=throttle(z[raw],q.T,h,maximum=0,window=h)
                masks={"all":base,"thin":np.isin(z,keep),
                     "clear":base&meta_ok&((x["marks"]&(1<<j))>0)&((x["marks"]&(1<<(j+8)))==0),
                     "liquid":base&(b["size"][loc]>=1.e8)}
                for group,mask in masks.items():
                    sel=mask&live
                    if not sel.any():continue
                    count=mask&in_span
                    ids=np.flatnonzero(sel);yy=y[ids]
                    a=roll(t[ids],yy,n);valid=a[:,0]>0
                    with_day=a[valid,1:]/a[valid,0,None]
                    expected,win,net,win_net=with_day.mean(0)
                    assert (a[:,0]<=pool[:,0]).all()
                    meta=dict(period=period,key=name,horizon=h,scope=group)
                    info=dict(**meta,attempts=count.sum(),observed=len(ids),days=int(valid.sum()),
                        stocks=len(np.unique(x["s"][ids])),event=yy.mean(),median=np.median(yy),
                        ret=expected,win=win,net=net,win_net=win_net,
                        p05=np.quantile(yy,.05),p95=np.quantile(yy,.95),loss=(yy<=-.10).mean(),
                        gain=(yy>=.10).mean(),overlap=overlaps[ids].sum(),
                        event_win=(yy>1.e-12).mean(),event_net=((1+yy)*.999/1.001-1.).mean(),
                        late=int((count&(x["t"]+h>=hi)).sum()),
                        misses=int((count&(x["t"]+h<hi)&((x["entry"]&BUY)==0)).sum()),
                        unmarked=int((count&(x["t"]+h<hi)&((x["entry"]&BUY)!=0)&~np.isfinite(y)).sum()))
                    assert info["attempts"]==info["observed"]+info["late"]+info["misses"]+info["unmarked"]
                    rows.append(info)
                    same_pool=np.where(alt[:,0,None]>0,pool,0.)
                    market_with=np.where(a[:,0,None]>0,pool,0.)
                    for ref,cases,control in [("market",a,pool),("other",a,pool-a),("no_div",a,alt),
                         ("market_common",a,same_pool),("nondiv_common",alt,market_with)]:
                        for idx,metric in [(1,"ret"),(2,"win")]:
                            e,spread=contrast(cases,control,idx,h,
                                group=="all" and period=="test" and ref=="market" and metric=="ret")
                            claims.append(dict(**meta,ref=ref,metric=metric,**e))
                            if ref=="market" and metric=="ret" and group=="all" and period=="test":
                                years=q.years[lo:hi-h]
                                for yr in np.unique(years):
                                    active=valid&(years==yr)
                                    if active.any():
                                        calendars.append(dict(**meta,year=yr,n=int(a[active,0].sum()),
                                              days=int(active.sum()),ret=np.nanmean(a[active,1]/a[active,0]),
                                              market=np.nanmean(control[active,1]/control[active,0]),diff=np.nanmean(spread[active])))
        print(period,len(rows),flush=True)
        del f
    report=pd.DataFrame(claims)
    save(pd.DataFrame(rows),"viability")
    save(report,"benchmarks");save(pd.DataFrame(calendars),"market_years")
    save(pd.DataFrame(piv),"probe_pivots");save(pd.concat(events_out,ignore_index=True),"底背离逐条明细")
    print(report.query("period=='test' and key in ['ef13','ef2'] and scope=='all' and ref=='market' and metric=='ret'")[
        "key horizon left_n days left right diff lo hi".split()].round(5).to_string(index=False))


if __name__=="__main__":main()
