"""Paired horizon profiles. Freeze the same signal dates and member IDs, change only the mark date."""
from archive import np,pd,OUT,HORIZONS,COST,bit
from engine import Study,dates,tradable,shock,executable
from market import anchors
from risk import horizon,drawdown
from dense import picks,best
from session_limits import guard


def paths(s,t,upper):
    m=s.m
    a=m.bar[t]
    curve,enter,_=horizon(m,t,upper)
    z=picks(m,t)
    selected=z["discount_q"]
    if not selected.any():return
    post=m.bar[t+1:t+upper+1]
    valid=(post["px"]>0)&(np.maximum.accumulate(post["blocked"],axis=0)==0)
    ok=(enter[None,:]&valid)
    # Log-return decomposition uses only complete continuous observations.
    # Prices and membership were known before the next open.
    with np.errstate(divide="ignore",invalid="ignore"):
        intra=np.log(post["c"]/post["o"])
        night=np.vstack((np.zeros(len(a)),np.log(post["o"][1:]/post["c"][:-1])))
    intra=np.cumsum(np.where(np.isfinite(intra),intra,0.),axis=0)
    night=np.cumsum(np.where(np.isfinite(night),night,0.),axis=0)
    clean=ok&np.minimum.accumulate(valid,axis=0)
    for group in ("discount_q","normal","discount_bottom","market","strength_20","discount_20"):
        x=z[group]
        if not x.any():continue
        y=curve[:,x]
        y0=ok[:,x]
        k=y0.sum(1)
        n=x.sum()
        ret=np.divide((y*y0).sum(1),k,where=k>0,out=np.full(upper,np.nan))
        win=np.divide(((y>0)&y0).sum(1),k,where=k>0,out=np.full(upper,np.nan))
        nav=(1+y).mean(1)
        risk=np.maximum.accumulate(1-nav/np.maximum.accumulate(np.maximum(1,nav)))
        low=np.minimum.accumulate(np.minimum(0,y))
        for j in range(upper):
            cont=x&clean[j]
            if cont.any():
                daily=intra[j,cont].mean()
                over=night[j,cont].mean()
                assert abs((daily+over)-np.log(post["c"][j,cont]/post["o"][0,cont]).mean())<1e-8
            else: daily=over=np.nan
            yield dict(t=t,date=m.days[t],mark=m.days[t+1+j],h=j+1,group=group,
              n=n,covered=k[j],ret=ret[j],wins=win[j],carry=nav[j]-1,dd=risk[j],
              low=min(nav[:j+1].min()-1,0),ploss10=(y[j]<-.1).mean(),touch10=(low[j]<-.1).mean(),
              night=over,intra=daily,pre_open=post["gap"][0,x&enter].mean() if (x&enter).any() else np.nan,
              profit=(nav[j]>1))


def run():
    s=Study()
    rows=[]
    for period in ["full","recent","old"]:
        lo,hi=dates(s.m,period)
        for t in anchors(s.f,lo,hi,20,0,"dual"):
            guard()
            rows.extend(dict(period=period,**r) for r in paths(s,t,min(60,hi-t-1)))
    d=pd.DataFrame(rows)
    keys=["t","period","h"]
    for k in ("market","normal"):
        ctl=d.loc[d.group.eq(k),keys+["ret","wins","carry","night","intra"]]
        ctrl={col:f"{k}_{col}" for col in ctl if col not in keys}
        d=d.merge(ctl.rename(columns=ctrl),on=keys,how="left",validate="many_to_one")
        d[k+"_edge"]=d["carry"]-d[k+"_carry"]
    d.to_parquet(OUT/"profile_events.parquet",index=False)
    full=d[d.h==60][["t","period"]].drop_duplicates().assign(all_ages=True)
    q=d.merge(full,on=["t","period"],how="left")
    def summarize(z,rule):
        g=z.groupby(["period","h","group"])
        a=g.mean(numeric_only=True)
        a["n_events"]=g.size()
        a["worst"]=g.carry.min()
        a["median"]=g.carry.median()
        a["max_dd"]=g.dd.max()
        a["hit"]=g.profit.mean()
        a["edge_wins"]=g.market_edge.apply(lambda x:(x>0).mean())
        a["omitting_best"]=(g.market_edge.sum()-g.market_edge.max())/(g.size()-1)
        return a.reset_index().assign(eligibility=rule)
    pd.concat([summarize(d,"all_matured"),summarize(q[q.all_ages.eq(True)],"all_60")],
        ignore_index=True).to_csv(OUT/"profile.csv",index=False)
    print("marked paths",len(d))


if __name__=="__main__":run()
