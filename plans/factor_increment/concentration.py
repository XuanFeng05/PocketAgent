"""Attribute unusually high trade-weighted averages to selection within versus between signal dates."""
from factor_replay import *
from efi_stats import safe


def contributions(n,counts,income,windows=60):
    cs=np.r_[0.,np.cumsum(counts)]
    ps=np.r_[0.,np.cumsum(income)]
    k=int(np.argmax(cs[windows:]-cs[:-windows]))
    num=int(cs[k+windows]-cs[k])
    amt=float(ps[k+windows]-ps[k])
    return k,num,amt


def causal_active(q,x,v,period):
    legs=load_legs(period)
    raw=np.load(OUT/"test_positions.npy",mmap_mode="r")
    assert period=="test"
    return legs,np.unpackbits(raw,axis=1,bitorder="little")[:,:len(legs)].astype(bool)


def summarize(q,period,d,mask):
    y=d.net.to_numpy()[mask];t=d.signal.to_numpy()[mask]
    if not len(y):return {}
    lo,hi=q.span(period);n=hi-lo
    count=np.bincount(t-lo,minlength=n)
    sums=np.bincount(t-lo,weights=y,minlength=n)
    wins=np.bincount(t-lo,weights=y>1.e-12,minlength=n)
    group=sorted(np.flatnonzero(count>0),key=lambda i:(-count[i],i))
    head=int(group[0]);top=group[:5]
    k,volume,amt=contributions(n,count,sums)
    good=count>0
    info=dict(n=len(y),dates=int(good.sum()),net=y.mean(),win=(y>1.e-12).mean(),date_net=(sums[good]/count[good]).mean(),
        date_win=(wins[good]/count[good]).mean(),big_day=q.days[lo+head],big_n=int(count[head]),big_pct=count[head]/len(y),
        big_ret=sums[head]/count[head],big5_pct=count[top].sum()/len(y),effective_dates=len(y)**2/np.sum(count.astype(float)**2),
        start60=q.days[lo+k],end60=q.days[lo+k+59],events60=volume,share60=volume/len(y),
        omit60=(y.sum()-amt)/(len(y)-volume) if len(y)>volume else np.nan,
        omit_top=(y.sum()-sums[head])/(len(y)-count[head]) if len(y)>count[head] else np.nan,
        omit5=(y.sum()-sums[top].sum())/(len(y)-count[top].sum()) if len(y)>count[top].sum() else np.nan,
        year_count=len(set(q.years[t])),positive_dates=int((sums>0).sum()))
    return info


def run():
    q,x=inputs()
    _,v=features();rules=lock()
    d,selected=causal_active(q,x,v,"test")
    rows=[];traces=[]
    dated=read("replays").query("period=='test'").set_index(["side","key"])
    for j,a in enumerate([None]+rules):
        if a is not None and a.keep<0:continue
        for side in (SIDES if a is None else [a.side]):
            key=a.key if a else "baseline"
            active=selected[j]&(d.side.to_numpy()==side)&np.isfinite(d.net.to_numpy())
            metrics=summarize(q,"test",d,active)
            if not metrics:continue
            if a:
                expected=dated.loc[side,key]
                assert expected.n==metrics["n"]
                np.testing.assert_allclose(expected.net,metrics["net"],atol=1.e-12)
            rows.append(dict(side=side,key=key,**metrics))
            if key in ("baseline","menu_buy_broad","prior_082","prior_051","market_down",
                   "prior_093","jump1","menu_sell_latest_sideline","pulse_fast","menu_sell_v_rsi"):
                a1=d[active].groupby("signal").net.agg(["size","sum","mean"]).reset_index()
                a1["date"]=q.days[a1.signal.to_numpy()]
                traces.append(a1.assign(side=side,key=key))
    r=pd.DataFrame(rows)
    save(r,"concentration");save(pd.concat(traces,ignore_index=True),"date_detail")
    print(r.query("side==1 and key in ['baseline','menu_buy_broad','prior_082','market_down','prior_051']")[
        "key n dates net date_net effective_dates big_day big_n big5_pct start60 share60 omit60".split()].round(4).to_string(index=False))


if __name__=="__main__":run()
