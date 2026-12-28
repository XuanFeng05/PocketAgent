"""Fixed-horizon effects on existing prompts; all orientations chosen before the post-2018 review."""
from effects import *
from types import SimpleNamespace


def lock():
    d=obj("lock")
    assert d["hashes"]==obj("input_hashes")
    return [SimpleNamespace(**x) for x in d["choices"]]


def summarize(t,net,raw,n,deep):
    if not len(net):return dict(n=0)
    rows=totals(t,net,raw,n)
    ok=rows[:,0]>0
    m=(rows[ok,1:]/rows[ok,0,None]).mean(0)
    gt=net>1.e-12;lt=net< -1.e-12
    r=dict(n=len(net),dates=int(ok.sum()),net=net.mean(),win=gt.mean(),price=raw.mean(),
           by_date=m[0],win_date=m[1],price_date=m[2],loss10=(net<=-.1).mean(),gain10=(net>=.1).mean(),
           wins=int(gt.sum()),losses=int(lt.sum()),total_gain=net[gt].sum(),total_loss=net[lt].sum(),
           gain20=(net>=.2).mean(),loss20=(net<=-.2).mean(),worst=net.min(),best=net.max())
    if deep:
        r["p05"],r["median"],r["p95"]=np.quantile(net,[.05,.5,.95])
    return r


def details(t,net,raw,flag,tier,keep,n,h,market,deep,pre=None):
    res=measure(t,net,raw,flag,tier,n,h,market,detail=deep)
    if keep<0:return res
    direction=keep*2-1
    res["delta"]=res["diff"]*direction
    if np.isfinite(res["delta"]):
        res["low"]=res["lo"] if keep else -res["hi"]
        res["high"]=res["hi"] if keep else -res["lo"]
        res["win_delta"]=direction*(res["yes_win"]-res["no_win"])
        res["price_delta"]=direction*(res["yes_natural"]-res["no_natural"])
        res["common_keep"]=res["yes_net" if keep else "no_net"]
        res["common_drop"]=res["no_net" if keep else "yes_net"]
    if deep and "tier_diff" in res:
        res["within"]=res["tier_diff"]*direction
    base=pre if pre is not None else summarize(t,net,raw,n,deep)
    inside=(flag<0)|(flag==keep)
    retained=summarize(t[inside],net[inside],raw[inside],n,deep)
    res.update({"kept_"+k:v for k,v in retained.items()})
    if retained["n"]:
        res.update(retention=retained["n"]/base["n"],miss_win=base["wins"]-retained["wins"],
              skip_loss=base["losses"]-retained["losses"],
              profit_left=retained["total_gain"]/base["total_gain"] if base["total_gain"]>0 else np.nan,
              missed_profit=base["total_gain"]-retained["total_gain"],saved_loss=retained["total_loss"]-base["total_loss"],
              pnl_change=retained["net"]*retained["n"]-base["net"]*base["n"])
        for k in ["net","price","win","by_date","win_date","loss10","loss20","p05","median","p95"]:
            if k in base:res["lift_"+k]=retained[k]-base[k]
    return res


def evaluate(q,x,book,labels,v):
    frozen=lock()
    result=[];base=[];timer=time.monotonic()
    for period in ["test","middle","late","early","old","full"]:
        for side in SIDES:
            for h in HORIZONS:
                meta=dict(period=period,side=side,horizon=h)
                deep=period=="test" or h in (20,60)
                ids,t,net,raw,tier,n=subset(x,book,side,period,h)
                ref=summarize(t,net,raw,n,deep)
                base.append(dict(**meta,**ref))
                for a in frozen:
                    if a.side!=side:continue
                    r=details(t,net,raw,v[a.id,ids],tier,a.keep,n,h,a.market,deep,ref)
                    result.append(dict(**meta,key=a.key,id=a.id,market=a.market,keep=a.keep,train_enough=a.enough,**r))
            print(period,side,len(result),round(time.monotonic()-timer,1),flush=True)
    d=pd.DataFrame(result)
    primary=(d.period=="test")&((d.horizon==20)|((d.side==-1)&(d.horizon==60)))
    # Include all 433 states per side and period even when missing, constant or duplicated.
    p=d.loc[primary,"p"].fillna(1.).to_numpy()
    d.loc[primary,"holm"]=holm(p);d.loc[primary,"bh"]=bh(p)
    save(pd.DataFrame(base),"event_base")
    d.to_parquet(OUT/"effects.parquet",index=False)
    selection(q,d,labels)


def selection(q,d,labels):
    selected=d[(d.period=="test")&((d.horizon==20)|((d.side==-1)&(d.horizon==60)))].copy()
    subset_keys=["side","id","horizon"]
    for p in ["early","middle","late","old","full"]:
        part=d[d.period==p][subset_keys+["delta","lift_net","lift_win","within","days","enough"]].copy()
        part=part.rename(columns={c:p+"_"+c for c in part.columns if c not in subset_keys})
        selected=selected.merge(part,on=subset_keys,how="left",validate="one_to_one")
    identity=read("identities")[["id","side","canonical","polarity","signature"]]
    selected=selected.merge(labels[["key","family","label","source"]],on="key",validate="many_to_one")
    selected=selected.merge(identity,on=["id","side"],validate="many_to_one")
    selected["support"]=selected.train_enough&selected.enough&selected.early_enough
    selected["aligned"]=(selected.delta>0)&(selected.middle_delta>0)&(selected.late_delta>0)&(selected.early_delta>0)
    selected["qualified"]=selected.support&selected.aligned&(selected.holm<.05)&(selected.lift_net>0)&(selected.retention>=.20)
    selected["candidate"]=selected.support&selected.aligned&(selected.low>0)&(selected.lift_net>0)&(selected.retention>=.20)
    selected["canonical_key"]=labels.key.to_numpy()[selected.canonical.to_numpy()]
    selected["distinct"]=selected.id==selected.canonical
    save(selected,"tests")
    print("adjusted K",len(selected),flush=True)
    current=selected[selected.distinct]
    print(current.groupby(["side","horizon","market"])[["support","aligned","qualified","candidate"]].sum().to_string())
    print(current[current.qualified][["side","horizon","key","label","keep","retention","delta","within","holm","lift_net","lift_win"]].round(4).head(18).to_string(index=False))


if __name__=="__main__":
    q,x=inputs()
    evaluate(q,x,pd.read_parquet(OUT/"alerts.parquet"),*features())
