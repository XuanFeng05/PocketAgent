"""Date-weighted out-of-time comparisons, family of 24 tests fixed before evaluation."""
from standalone import *
from selection import weights


def daily(t,y,lo,hi):
    use=np.isfinite(y)
    ix=np.asarray(t[use],int)-lo
    assert (ix>=0).all() and (ix<hi-lo).all()
    return safe(np.bincount(ix,weights=np.asarray(y)[use],minlength=hi-lo),
                np.bincount(ix,minlength=hi-lo))


def interval(series,lag,boot):
    s=hac(series,lag)
    if boot:s.update(blocks(series))
    return s


def outcome(d,lo,hi,h,side,boot=False,fee=.001):
    d=d[(d.t>=lo)&(d.t<hi-h)]
    z=d[d[f"r{h}"].notna()]
    t=z.t.to_numpy();u=z.s.to_numpy()
    gross=z[f"r{h}"].to_numpy()
    bench=z[f"m{h}"].to_numpy()
    net=profit(side,1+gross,fee)
    def avg(a):return np.nanmean(daily(t,np.asarray(a),lo,hi-h))
    detail=dict(alerts=len(d),priced=len(t),names=len(np.unique(u)),dates=len(np.unique(t)),
        change=avg(gross),market=avg(bench),net=avg(net),net_per_row=net.mean(),
        directional_win=avg(side*gross>1.e-12),win=avg(net>1.e-12),
        loss10=avg(net<=-.1),median=np.median(net),p05=np.quantile(net,.05),p95=np.quantile(net,.95),
        shock=avg(np.clip(net,-.30,.30)),edge_win=avg(side*(gross-bench)>0))
    tests={}
    tests["market"]=daily(t,side*(gross-bench),lo,hi-h)
    if h==20:
        near=z.near.to_numpy()
        tests["peer"]=daily(t,side*(gross-near),lo,hi-h)
        detail.update(fill_rate=d["fill"].mean(),quoted=z.quoted.mean(),exitable=z.exitable.mean(),
          paired=np.isfinite(near).sum(),near=avg(near),distance=avg(z.distance),
          blocked=(~d["fill"]).sum(),isolated=(d["fill"]&d.r20.isna()).sum(),
          near_win=avg(np.where(np.isfinite(near),side*(gross-near)>0,np.nan)))
    tests["absolute"]=daily(t,net,lo,hi-h)
    for name,y in tests.items():
        rpt=interval(y,2*h,boot)
        if name=="absolute":
            daily_net=y
            np.testing.assert_allclose(rpt["diff"],detail["net"])
        detail.update({name+"_"+k:v for k,v in rpt.items()})
    return detail,pd.DataFrame(dict(t=np.arange(lo,hi-h),**tests))


def priority_diagnostics(q):
    a=read("priority_dates")
    out=[];eras=[];waves=[]
    lo,hi=q.span("test")
    for (model,side),j in a.groupby(["model","side"]):
        meta=dict(model=model,side=side)
        j=j.sort_values("t");tt=j.t.to_numpy()
        slots=j.slots.to_numpy();diff=j["diff"].to_numpy()
        numerator=diff*slots
        assert (np.diff(tt)>0).all()
        touch=np.flatnonzero(abs(numerator)>1.e-10)
        z=dict(**meta,active_days=len(touch),win_days=(diff>1.e-10).sum(),lose_days=(diff< -1.e-10).sum(),
                drop_best=(numerator.sum()-numerator.max())/(slots.sum()-slots[numerator.argmax()]),
                drop_worst=(numerator.sum()-numerator.min())/(slots.sum()-slots[numerator.argmin()]))
        # Straight block resample ratio with original seat denominator in each draw.
        tags=np.zeros((hi-lo,2));tags[tt-lo]=np.column_stack([numerator,slots])
        n=hi-lo;sz=120;m=math.ceil(n/sz);rng=np.random.default_rng(1740)
        # Circular blocks ensure the final observations have full inclusion weight.
        starts=rng.integers(0,n,size=(5000,m))
        total=np.cumsum(np.r_[np.zeros((1,2)),tags,tags[:sz]],axis=0)
        ends=starts+sz;ends[:,-1]-=sz*m-n
        samples=(total[ends]-total[starts]).sum(axis=1)
        z["block_lo"],z["block_hi"]=np.nanquantile(safe(*samples.T),[.025,.975])
        if side==1:
            wave=np.cumsum(np.r_[True,np.diff(tt)>20])
            for i in np.unique(wave):
                ok=wave==i
                waves.append(dict(**meta,wave=i,start=q.days[tt[ok][0]],end=q.days[tt[ok][-1]],
                   dates=ok.sum(),seats=slots[ok].sum(),diff=numerator[ok].sum()/slots[ok].sum(),
                   without=numerator[~ok].sum()/slots[~ok].sum()))
        for yr in np.unique(q.years[tt]):
            ok=q.years[tt]==yr
            eras.append(dict(**meta,year=yr,dates=ok.sum(),seats=slots[ok].sum(),
                 ret=np.average(j.selected_net[ok],weights=slots[ok]),
                 base=np.average(j.basic[ok],weights=slots[ok]),diff=numerator[ok].sum()/slots[ok].sum(),
                 without=numerator[~ok].sum()/slots[~ok].sum()))
        out.append(z)
    save(pd.DataFrame(out),"priority_robust");save(pd.DataFrame(eras),"priority_year")
    save(pd.DataFrame(waves),"priority_wave")
    return pd.DataFrame(out)


def evaluate(q,path="signals"):
    data=pd.read_parquet(OUT/(path+".parquet"))
    cal=calendar(q);p=panel()
    stats=[];dates=[];panels=[]
    for (m,side),d in data.groupby(["model","side"]):
        name=(list(MODELS)+["Self","Delta","EMA"])[m]
        meta=dict(model=name,side=side)
        for period in PERIODS:
            lo,hi=q.span(period)
            for h in HORIZONS if period=="test" else [20]:
                e,f=outcome(d,lo,hi,h,side,h==20 and period=="test")
                stats.append(dict(**meta,period=period,h=h,**e))
                if period=="test" and h==20:dates.append(f.assign(**meta))
        lo,hi=q.span("test")
        t=d.t.to_numpy();s=d.s.to_numpy()
        dec=cal.below.to_numpy()[t];board=q.stocks.board.to_numpy()[s]
        gate=cal.gate.to_numpy(bool)[t]
        strict=(p["flag"][np.minimum(t+1,q.T-1),s]&(STRICT_BUY if side==1 else STRICT_SELL))>0
        tags={"gate":gate,"no_gate":~gate,"b80":dec>=.8,"b60_80":(dec>=.6)&(dec<.8),
              "b40_60":(dec>=.4)&(dec<.6),"b20_40":(dec>=.2)&(dec<.4),"b20":dec<.2,
              "strict":strict,"clear":strict&d.exitable.to_numpy(),
              "fee3":t>=lo,"main":board==0,"gem":board==1,"star":board==2}
        tags.update({str(yr):q.years[t]==yr for yr in range(2019,2027)})
        for k,tag in tags.items():
            if not tag.any():continue
            e,_=outcome(d[tag],lo,hi,20,side,fee=.003 if k=="fee3" else .001)
            panels.append(dict(**meta,bucket=k,**e))
        print(name,side,len(d),flush=True)
    save(pd.DataFrame(stats),path+"_summary")
    save(pd.DataFrame(panels),path+"_slice")
    save(pd.concat(dates,ignore_index=True),path+"_days")
    if path!="signals":return
    family=[]
    a=read("priority").query("period=='test' and mode=='original' and k==5 and model!='legacy'")
    z=priority_diagnostics(q)
    for _,r in a.merge(z,on=["side","model"]).iterrows():
        family.append(dict(model=r.model,side=r.side,item="priority",n=r.crowded,
          **{k:r[k] for k in ["diff","se","lo","hi","p","block_lo","block_hi"]}))
    for r in stats:
        if r["period"]!="test" or r["h"]!=20:continue
        for item in ["peer","market"]:
            family.append(dict(model=r["model"],side=r["side"],item=item,n=r[item+"_days"],
               **{k:r[item+"_"+k] for k in ["diff","se","lo","hi","p","block_lo","block_hi"]}))
    a=pd.DataFrame(family).sort_values(["side","item","model"])
    assert len(a)==24 and not a.duplicated(["model","side","item"]).any()
    a["holm"]=holm(a.p)
    a["pass05"]=(a["holm"]<=.05)&(a["diff"]>0)&(a.n>=np.where(a.item=="priority",20,100))
    save(a,"family24")
    print(a[["model","side","item","diff","lo","hi","block_lo","block_hi","holm","pass05"]].round(5).to_string(index=False))


if __name__=="__main__":evaluate(Study())
