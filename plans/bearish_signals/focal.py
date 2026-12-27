"""Point-in-time ledger, adverse excursions and drift after the stand-alone 20-session alert."""
from core import OUT, np, pd, HORIZONS, SPANS, dates, net_short, bit, csv, save
from study import locked
from matrix import C
from checks import Samples
from outcomes import DOWN_OPEN, UP_END, BELOW_REF, price_limits
from archive import library
from reviewed_actions import Adjustments

FOCUS="climax_q"


def locations(q,key):
    j=q.ix[key]
    flat=np.flatnonzero((q.mask[:,j//8]&(1<<(j%8)))!=0)
    t=np.searchsorted(q.book.edges,flat,side="right")-1
    s=q.book.obs["stock"][flat].astype(int)
    return flat,t,s


def carry_ratios(m,t,stock,h):
    """Signal time and before are never used to identify which future extrema occur first."""
    days=t[:,None]+np.arange(1,h+1)
    ids=stock[:,None]
    op=m.bar["o"][t+1,stock]
    review=Adjustments(m)
    mul=review(days,ids)/review(t+1,stock)[:,None]
    ok=op>0
    def rel(col):
        b=m.bar[col][days,ids]
        return np.divide(b*mul,op[:,None],out=np.full_like(b,np.nan),where=ok[:,None]&(b>0))
    return rel("o"),rel("h"),rel("l"),rel("c")


def stamp(x):
    early=x.argmax(axis=1)+1
    return np.where(x.any(axis=1),early,0)


def roster(q,key):
    m=q.m
    flat,t,s=locations(q,key)
    idx=q.book.obs[flat]
    x=m.bar[t,s]
    n=len(s)
    counts=q.counts[:,q.ix[key]][t]
    names=library().names
    now=m.days[t]
    brand=np.array([names.get(c,"") for c in m.names])
    ref=x["op"]/(1+x["gap"])
    width=np.where(m.star[s]|(m.gem[s]&(now>="2020-08-24")),.20,.10)
    top=np.floor(ref*(1+width)*100+.5000001)/100
    table=dict(index=flat,t=t,date=now,s=s,symbol=m.names[s],name=brand[s],
      board=np.array(["主板","创业板","科创板"])[m.board[s]],n=counts,
      premium=x["d"],z=x["z"],atr=x["atr"],vol=x["vol"],hv=bit(x,86),triple=x["vol"]>=3.,
      px=x["px"],amount=x["amt"],move=x["move"],r5=x["r5"],r20=x["r20"],r60=x["r60"],
      at_up=x["px"]>=top-1.e-7,week_up=bit(x,0),week_down=bit(x,1),rsi=x["rsi"],
      weak=x["c"]<(x["l"]+x["h"])*.5,red=x["c"]>=x["o"],
      b=q.cal.b.to_numpy()[t],a=q.cal.a.to_numpy()[t],gate=q.gates["dual"][t])
    actions=Adjustments(m)
    control=np.load(OUT/"revised_market.npy")
    for j,h in enumerate(HORIZONS):
        valid=(t+h<m.end)&((t>=m.cut)|(t+h<m.cut))
        ratios=idx["ratio"][:,j].copy()
        ratios[valid]*=actions.ratio(t[valid],s[valid],h)
        table[f"net{h}"]=np.where(valid,net_short(ratios),np.nan)
        table[f"status{h}"]=idx["status"][:,j]
        table[f"random{h}"]=np.where(valid,control[t,j],np.nan)
    df=pd.DataFrame(table)
    df["rank"]=df.groupby("t").premium.rank(ascending=False,method="first").astype(int)
    return df


def path_metrics(q,df):
    m=q.m
    mat=df[df.net20.notna()].copy()
    t,s=mat.t.to_numpy(),mat.s.to_numpy()
    o,h,l,c=carry_ratios(m,t,s,20)
    np.testing.assert_allclose(net_short(c[:,-1]),mat.net20,rtol=0,atol=1.e-11)
    mat["entry"]=m.days[t+1]
    mat["end"]=m.days[t+20]
    mat["entry_raw"]=m.bar["op"][t+1,s]
    mat["end_raw"]=m.bar["px"][t+20,s]
    mat["high"]=np.nanmax(h,axis=1)-1.
    mat["low"]=1.-np.nanmin(l,axis=1)
    mat["up10_d"]=stamp(h>=1.10-1.e-12)
    mat["down10_d"]=stamp(l<=.90+1.e-12)
    mat["up20_d"]=stamp(h>=1.20-1.e-12)
    mat["down20_d"]=stamp(l<=.80+1.e-12)
    u=mat.up10_d;d=mat.down10_d
    mat["hit10"]=np.select([(u>0)&((u<d)|(d==0)),(d>0)&((d<u)|(u==0)),(d>0)&(u==d)],
                        ["up","down","tie"],default="none")
    mat["bar_count"]=np.isfinite(c).sum(axis=1)
    mat["opening_gap"]=m.bar["gap"][t+1,s]
    mat["open_down"]=(mat.status20&DOWN_OPEN)>0
    mat["high_end"]=(mat.status20&UP_END)>0
    mat["below"]=(mat.status20&BELOW_REF)>0
    width=np.where(m.star[s]|(m.gem[s]&(m.days[t+1]>="2020-08-24")),.20,.10)
    cap=np.floor(mat.entry_raw/(1+mat.opening_gap)*(1.+width)*100+.5000001)/100
    mat["open_up"]=mat.entry_raw>=cap-1.e-7
    rev=Adjustments(m)
    mat["short_at_signal"]=net_short(m.bar["c"][t+20,s]/m.bar["c"][t,s]*rev(t+20,s)/rev(t,s))
    for j,series in (("open1",o[:,0]),("close1",c[:,0]),("open2",o[:,1]),("open3",o[:,2]),("close5",c[:,4])):
        mat[j]=net_short(c[:,-1]/series)
    mat["cool"]=False
    for modern in (True,False):
        next_day=np.zeros(len(m.names))
        yes=np.zeros(len(df),bool)
        for i,day,sid in df[["t","s"]].itertuples():
            if (day>=m.cut)==modern and day>=next_day[sid]:
                yes[i]=True
                next_day[sid]=day+20
        mat.loc[mat.index.isin(df.index[yes]),"cool"]=True
    return mat,o,h,l,c


def weighted(a):
    """One weight per market day, split over its selected stocks."""
    return (1./a.groupby("t").t.transform("size").to_numpy())/a.t.nunique()


def stats(a):
    w=weighted(a)
    r=a.net20.to_numpy()
    def average(x):return float(np.dot(np.asarray(x,dtype=float),w))
    return dict(n=len(a),dates=a.t.nunique(),names=a.s.nunique(),net=average(r),
        down=average(r>-.002+1.e-12),win=average(r>1.e-12),random=average(a.random20),
        omit_best=(a.groupby("t").net20.mean().sort_values().iloc[:-1].mean()),
        mean_up=average(a.high),mean_down=average(a.low),up10=average(a.up10_d>0),down10=average(a.down10_d>0),
        up20=average(a.up20_d>0),down20=average(a.down20_d>0),
        profit10=average(r>=.10),loss10=average(r<=-.10),loss20=average(r<=-.20),
        up_first=average(a.hit10=="up"),down_first=average(a.hit10=="down"),tie=average(a.hit10=="tie"),
        neither=average(a.hit10=="none"),gain_after_squeeze=average((a.up10_d>0)&(a.net20>0)),
        worst=r.min(),best=r.max(),pooled=r.mean(),pooled_win=(r>0).mean(),
        ticker=a.groupby("s").net20.mean().mean(),median_ticker=a.groupby("s").net20.mean().median(),
        same20=average(a.bar_count==20),gap=average(a.opening_gap))


def groups(a):
    return {"all":np.ones(len(a),bool),"cooldown":a.cool,"complete":a.bar_count==20,
        "one":a.n==1,"2_5":a.n.between(2,5),"6_15":a.n.between(6,15),"16+":a.n>=16,
        "10_15":a.premium<.15,"15_20":(a.premium>=.15)&(a.premium<.20),
        "20_30":(a.premium>=.20)&(a.premium<.30),"30_50":(a.premium>=.30)&(a.premium<.50),"50+":a.premium>=.50,
        "dual":a.gate,"other":~a.gate,"cool_market":a.b<.05,"warm_market":(a.b>=.05)&(a.b<.20),
        "hot_market":a.b>=.20,"very_hot":a.b>=.30,"record":a.hv&~a.triple,
        "triple":a.triple&~a.hv,"both":a.hv&a.triple,
        "main":a.board=="主板","growth":a.board=="创业板","star":a.board=="科创板",
        "sh":a.symbol.str.endswith("SH"),"sz":a.symbol.str.endswith("SZ"),
        "weak":a.weak,"firm":~a.weak,"week_up":a.week_up,"week_down":a.week_down,
        "limit_today":a.at_up,"off_limit":~a.at_up,"up_open":a.open_up,"down_open":a.open_down,
        "normal_open":~a.open_up&~a.open_down,"no_limit":~a.at_up&~a.open_up&~a.open_down,
        "fall_open":a.opening_gap<0,"higher_open":a.opening_gap>=0,
        "big_gap":a.opening_gap>=.05,"deep_gap":a.opening_gap<=-.05,
        "ex2015":~a.date.str.startswith("2015"),"ex2024":~a.date.str.startswith("2024"),
        "before_2024":a.date<"2024","from_2024":a.date>="2024",
        "funds1":a.amount<1e8,"funds2":(a.amount>=1e8)&(a.amount<5e8),"funds3":a.amount>=5e8}


def aggregate(m,mat,c,h,l):
    profiles=[];exit_times=[];paths=[];per_ticker=[]
    for span in SPANS:
        lo,hi=dates(m,span)
        use=((mat.t>=lo)&(mat.t+20<hi)).to_numpy()
        frame=mat[use]
        for name,test in groups(frame).items():
            f=frame[test]
            if len(f)<2:continue
            profiles.append(dict(period=span,category=name,**stats(f)))
        for method in ["short_at_signal","open1","close1","open2","open3","close5"]:
            f=frame[frame[method].notna()]
            weights=weighted(f)
            net=f[method].to_numpy()
            exit_times.append(dict(period=span,entry=method,n=len(f),dates=f.t.nunique(),net=weights@net,
               comparison=weights@f.net20.to_numpy(),win=weights@(net>0),gap=weights@f.opening_gap.to_numpy()))
        cols=np.flatnonzero(use)
        w=weighted(frame)
        # Daily path of the same D20 cohort. Carry the last visible price during a missing quote.
        close=c[cols].copy()
        for i in range(1,20):
            close[:,i]=np.where(np.isfinite(close[:,i]),close[:,i],close[:,i-1])
        adverse=np.maximum.accumulate(np.nan_to_num(h[cols],nan=1.),axis=1)-1
        favorable=1-np.minimum.accumulate(np.nan_to_num(l[cols],nan=1.),axis=1)
        val=net_short(close)
        for j in range(20):
            paths.append(dict(period=span,day=j+1,n=len(frame),net=w@val[:,j],win=w@(val[:,j]>0),
                rise10=w@(adverse[:,j]>=.1-1e-12),fall10=w@(favorable[:,j]>=.1-1e-12),
                adverse=w@adverse[:,j],favorable=w@favorable[:,j]))
        if span in ["full","old"]:
            block=frame.assign(hit=frame.net20>0).groupby("symbol")
            per_ticker.append(block.agg(n=("net20","size"),win=("hit","mean"),net=("net20","mean"),
                mean_random=("random20","mean"),worst=("net20","min"),latest=("date","max"))
                .reset_index().assign(period=span))
    save(pd.DataFrame(profiles),"profiles")
    save(pd.DataFrame(exit_times),"entry_time")
    save(pd.DataFrame(paths),"paths")
    save(pd.concat(per_ticker,ignore_index=True),"names")


def main():
    assert FOCUS==locked()[20]
    q=Samples()
    df=roster(q,FOCUS)
    df.to_parquet(OUT/"focal.parquet",index=False)
    print("focal",len(df),flush=True)
    mat,o,h,l,c=path_metrics(q,df)
    mat.to_parquet(OUT/"focal20.parquet",index=False)
    aggregate(q.m,mat,c,h,l)
    b=csv("profiles").query("category=='all'")
    for r in b.itertuples():
        exp=csv("quality").query("period==@r.period & h==20 & key==@FOCUS & gate=='daily' & policy=='confirmed_step'").iloc[0]
        np.testing.assert_allclose([r.n,r.net,r.win,r.down,r.dates],
            [exp.n,exp.net,exp.win,exp.down,exp.dates],atol=1.e-10,rtol=0)
    print(b["period n names net win mean_up mean_down up_first down_first tie neither worst".split()].round(4).to_string(index=False))


if __name__=="__main__":main()
