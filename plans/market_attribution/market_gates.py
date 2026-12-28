"""Observable day states and gross opportunity measurement. No future variable in the gates."""
from timing_data import *
from match_universe import broad_path
from factor_replay import path_stats,evaluate
from types import SimpleNamespace

LABELS={
 "always":"原有信号都接纳","weak80":"至少 80% 在 EMA26 下","dual":"双重市场超跌",
 "up10":"上涨占比不超过 10%","discount":"深折价占比至少 20%","atr":"下偏 3 ATR 占比至少 10%",
 "streak":"连续两日双重超跌","onset":"双重超跌首日","lows":"净新高率不超过 −10%",
 "cold":"市场冰点代理","improve":"上涨占比较昨天回升","drop":"全市场平均跌幅至少 3%",
 "dual_up":"双重超跌且上涨占比回升","dual_lows":"双重超跌且净新高率 ≤ −10%",
 "strong":"过半股票收回日内振幅的一半"}
GATES=list(LABELS)
def definitions(f):
    a=f.gate.to_numpy(bool)
    assert np.array_equal(a,(f.b>=.2)&(f.a>=.1))
    prior=np.r_[False,a[:-1]]
    lows=(f.net<=-.1).to_numpy()
    c=f.inc.shift(1).rolling(250).quantile(24/249,interpolation="nearest")
    u=f.wide.shift(1).rolling(250).quantile(225/249,interpolation="nearest")
    more=f.inc>f.inc.shift()
    out=dict(always=np.ones(len(f),bool),weak80=f.below>=.8,dual=a,up10=f.inc<=.1,discount=f.b>=.2,
        atr=f.a>=.10,streak=a&prior,onset=a&~prior,lows=lows,cold=(f.inc<=c)&(f.wide>=u),
        improve=more,drop=f.ret<=-.03,dual_up=a&more,dual_lows=a&lows,strong=f.strength>=.5)
    assert list(out)==GATES
    return {k:np.asarray(v,dtype=bool) for k,v in out.items()}


def exposure_dates(t,distance=20):
    dates=np.unique(t)
    if not len(dates):return []
    use=[dates[0]]
    for m in dates[1:]:
        if m-use[-1]>=distance:use.append(m)
    return use


def compare(y,flag,lag=40):
    """Mean earned on allowed dates minus mean on other dates, on the calendar clock."""
    yes=np.isfinite(y)&flag;no=np.isfinite(y)&~flag
    ny=yes.sum();nn=no.sum()
    cnt=dict(yes=int(ny),no=int(nn),yes_sep=len(exposure_dates(np.flatnonzero(yes))),
            no_sep=len(exposure_dates(np.flatnonzero(no))))
    if min(ny,nn)==0:return cnt
    yy=y[yes];zz=y[no]
    left=yy.mean();right=zz.mean()
    d=left-right
    payload=dict(left=left,right=right,a_win=(yy>0).mean(),b_win=(zz>0).mean(),a_med=np.median(yy),
            b_med=np.median(zz),a05=np.quantile(yy,.05),b05=np.quantile(zz,.05),**cnt)
    if min(ny,nn)<2:return dict(**payload,diff=d,p=np.nan)
    impact=np.zeros(len(y))
    impact[yes]=(yy-left)*len(y)/ny
    impact[no]=-(zz-right)*len(y)/nn
    res=hac(d+impact,lag)
    res.pop("days")
    assert abs(res["diff"]-d)<1.e-12
    return dict(**payload,**res)


def resample(y,f,seed=351960,window=120,reps=5000):
    """Paired moving-block sampling of observations, with ratios reestimated in each draw."""
    rng=np.random.default_rng(seed)
    n=len(y);m=int(np.ceil(n/window))
    u=rng.integers(0,n-window+1,size=(reps,m));v=u+window;v[:,-1]-=m*window-n
    def draw(z):
        p=np.r_[0.,np.cumsum(z)]
        return np.sum(p[v]-p[u],axis=1)
    def arm(bit):
        use=np.isfinite(y)&bit
        return safe(draw(np.where(use,y,0.)),draw(use))
    sims=arm(f)-arm(~f)
    if not np.isfinite(sims).any():return dict(block_draws=0)
    a,b=np.nanquantile(sims,[.025,.975])
    return dict(block_lo=a,block_hi=b,block_draws=int(np.isfinite(sims).sum()))


def streams(q,p,m,d,legs):
    lo,hi=q.span(p)
    def arrange(t,y):
        return safe(np.bincount(t-lo,weights=y,minlength=hi-lo),np.bincount(t-lo,minlength=hi-lo))
    actual=legs[legs.status.eq("closed")]
    market=m.m_1_20.to_numpy()[lo:hi].copy();market[-20:]=np.nan
    fixed=d[(d.t>=lo)&(d.t+20<hi)]
    return dict(market=market,live=arrange(legs.signal.to_numpy(),legs.net.to_numpy()),
             closed=arrange(actual.signal.to_numpy(),actual.net.to_numpy()),
             fixed=arrange(fixed.t.to_numpy(),fixed.strategy.to_numpy()),
             same=arrange(legs.signal.to_numpy(),legs.market.to_numpy()),
             extra=arrange(legs.signal.to_numpy(),legs.selection.to_numpy()))


def screen(q,m,rules):
    all_=pd.read_parquet(OUT/"attributed.parquet")
    daily=read("fixed_days").query("side==1 and horizon==20 and scope=='entries'")
    rows=[];bins=[]
    for p in DATES:
        lo,hi=q.span(p)
        legs=all_[(all_.period==p)&(all_.side==1)]
        stage=streams(q,p,m,daily,legs)
        for scope,y in stage.items():
            for key in GATES[1:]:
                f=rules[key][lo:hi]
                stats=compare(y,f)
                if p=="test" and scope in ("market","live","fixed"):
                    stats.update(resample(y,f))
                rows.append(dict(period=p,scope=scope,key=key,name=LABELS[key],**stats))
            for field,cuts in {"below":[0,.6,.7,.8,.9,.95,1.001],"inc":[0,.1,.2,.4,.6,.8,1.001],
                            "b":[0,.05,.1,.2,.3,.5,1.001],"a":[0,.025,.05,.10,.2,.3,1.001],
                            "net":[-1,-.3,-.2,-.1,0,.1,1.001]}.items():
                vals=m[field].to_numpy()[lo:hi]
                for left,right in zip(cuts,cuts[1:]):
                    i=(vals>=left)&(vals<right)&np.isfinite(y)
                    if not i.any():continue
                    a=y[i]
                    bins.append(dict(period=p,scope=scope,field=field,low=left,high=right,dates=len(a),
                         separate=len(exposure_dates(np.flatnonzero(i))),mean=a.mean(),median=np.median(a),
                         p05=np.quantile(a,.05),win=(a>0.).mean(),loss10=(a<-.1).mean()))
    tab=pd.DataFrame(rows)
    primary=(tab.period=="test")&tab.scope.isin(["market","live"])
    assert primary.sum()==28
    tab.loc[primary,"holm"]=holm(tab.loc[primary,"p"].fillna(1.).to_numpy())
    tab["enough"]=(tab.yes>=15)&(tab.no>=15)&(tab.yes_sep>=5)&(tab.no_sep>=5)
    save(tab,"day_tests");save(pd.DataFrame(bins),"regimes");save(tab[primary],"family28")
    print(tab[primary&(tab.scope=="live")][["key","yes","no","yes_sep","no_sep","left","right","diff","lo","hi","holm","enough"]].round(4).to_string(index=False),flush=True)


if __name__=="__main__":
    q=Study();m=read("market_daily")
    rules=definitions(m)
    save(pd.DataFrame(dict(date=q.days,**rules)),"gates")
    screen(q,m,rules)
