"""Wait for deterioration after a market-wide overheat. No prior buy required."""
from checks import Samples
from core import np, pd, dates, HORIZONS, SPANS, spaced, save, net_short, bit

LABELS=dict(now="信号后次开",one="机械等 1 日",five="机械等 5 日",
    shrink="超涨占比减少",weak="上涨不足四成",both="超涨减少且上涨不足四成",off="不再满足双门槛",
    twice="超涨占比连续收缩两日",fall="市场均跌至少 2%",
    down="个股首次收跌",breakdown="个股收破前日低点",efi="个股 EFI2 转弱",boll="个股跌回布林上轨内")


def when(q,t,ids):
    """Return only first observed trigger per rule in the event's five-session watch period."""
    b=q.cal.b.to_numpy()
    p=q.cal.rise.to_numpy()
    hold={k:np.full(len(ids),-1,int) for k in LABELS}
    for name,n in (("now",0),("one",1),("five",5)):hold[name][:]=n
    for lag in range(1,6):
        j=t+lag
        shrink=b[j]<b[j-1]
        weak=p[j]<.4
        a=q.m.bar[j]
        v=a["valid"]>0
        x=a[ids]
        prev=q.m.bar[j-1,ids]
        checks=dict(shrink=shrink,weak=weak,both=shrink and weak,
            off=not q.gates["dual"][j],twice=lag>=2 and shrink and b[j-1]<b[j-2],
            fall=a["move"][v].astype(float).mean()<=-.02,
            down=(x["move"]<0)&(x["c"]>0),
            breakdown=(x["c"]>0)&(prev["l"]>0)&(x["c"]<prev["l"]),
            efi=bit(x,34)|bit(x,38),boll=bit(x,77))
        for name,check in checks.items():
            selected=(hold[name]<0)&check
            hold[name][selected]=lag
    return hold


def block(q,t,h):
    day=q.book.day(t)
    ids=day["stock"][q.pick(t,"mirror")]
    if not len(ids):return []
    watch=when(q,t,ids)
    m=q.m
    from reviewed_actions import Adjustments
    if not hasattr(q,"repricer"):q.repricer=Adjustments(m)
    delta=np.full((6,len(ids)),np.nan)
    rmarket=np.empty(6)
    for lag in range(6):
        j=t+lag
        pair=m.bar[j+1:j+h+1,ids]
        op=pair[0]["o"]
        last=pair[-1]["c"]
        ok=(op>0)&(last>0)&~(pair["blocked"]>0).any(0)
        delta[lag,ok]=net_short(last[ok]/op[ok]*q.repricer.ratio(j,ids[ok],h))
        market=q.book.day(j)["ratio"][:,HORIZONS.index(h)]
        rmarket[lag]=np.nanmean(net_short(market))
    np.testing.assert_allclose(delta[0],net_short(day["ratio"][q.pick(t,"mirror"),HORIZONS.index(h)]),
                               rtol=0,atol=1e-10,equal_nan=True)
    base=np.nan_to_num(delta[0])
    rows=[]
    for k,lag in watch.items():
        eligible=lag>=0
        raw=delta[lag,np.arange(len(ids))]
        valid=eligible&np.isfinite(raw)
        counted=np.where(valid,raw,0.)
        count=int(valid.sum())
        triggered=int(eligible.sum())
        matched=valid&np.isfinite(delta[0])
        def mean(x,z):return x[z].mean() if z.any() else np.nan
        rows.append(dict(t=t,date=m.days[t],key=k,label=LABELS[k],h=h,n=len(ids),triggered=triggered,
            paired=count,coverage=count/len(ids),wait=mean(lag,valid),net=mean(raw,valid),
            win=mean(raw>1.e-12,valid),market=mean(rmarket[lag],valid),
            style=mean(raw-rmarket[lag],valid),original=base.mean(),
            with_skips=counted.mean(),delta=counted.mean()-base.mean(),same_ids=int(matched.sum()),
            paired_change=mean(raw-base,matched),beat=int(counted.mean()>base.mean()+1.e-10)))
    return rows


def main():
    q=Samples(revised=True);result=[]
    cache={}
    for period in SPANS:
        lo,hi=dates(q.m,period)
        for h in HORIZONS:
            for t in spaced(np.flatnonzero(q.gates["dual"]),h+5,start=lo,end=hi):
                if (t,h) not in cache:cache[t,h]=block(q,t,h)
                result.extend(dict(period=period,**r) for r in cache[t,h])
    df=pd.DataFrame(result)
    save(df,"confirm_events")
    g=df.groupby(["period","h","key","label"])
    panels=g["coverage wait net win market style original with_skips delta paired_change beat".split()].mean()
    panels["events"]=g.size()
    panels["confirmed_events"]=g.net.count()
    panels["selected"]=g.n.sum()
    panels["paired"]=g.paired.sum()
    panels["triggers"]=g.triggered.sum()
    panels["omit_best"]=(g.delta.sum()-g.delta.max())/(g.size()-1).replace(0,np.nan)
    x=panels.reset_index()
    save(x,"confirm")
    print(x.query("period=='full' and h==20")[["key","events","paired","win","net","market","with_skips","delta"]]
          .round(4).to_string(index=False))


if __name__=="__main__":main()
