"""Forward price tests on every alert. The holding window includes the entry session."""
from turns import *
from pairing import load_sets,PERIODS

HORIZONS=[5,10,20,60]


def isolated(q):
    return np.cumsum((q.bars["flag"]&BLOCK)!=0,axis=1,dtype="i2").reshape(-1)


def forward(q,barriers,z,side,n,hi=None):
    """t close decision -> t+1 open, t+n close. Untradable close stays a price mark."""
    if hi is None:hi=q.T
    inside=z%q.T+n<hi
    p=z[inside]
    tradable=q.traded(p,side)
    quote=(q.flat["flag"][p+n]&VALID)!=0
    clear=barriers[p+n]==barriers[p+1]
    ok=tradable&quote&clear
    good=p[ok]
    limit=(q.flat["flag"][good+n]&(SELL_C if side==1 else BUY_C))==0
    change=q.flat["cl"][good+n]/q.flat["op"][good+1]
    result=pd.DataFrame(dict(z=good,s=good//q.T,t=good%q.T,gross=change-1,
                            net=profit(side,change),limit=limit))
    return result,dict(attempts=len(z),censored=int((~inside).sum()),missed=int((~tradable).sum()),
           unknown_exit=int((tradable&(~quote|~clear)).sum()),limit_exit=int(limit.sum()))


def forward_stats(a):
    daily=a.groupby("t",sort=False).net.mean()
    x=a.net
    return dict(n=len(a),stocks=a.s.nunique(),dates=len(daily),gross=a.gross.mean(),
           net=x.mean(),win=(x>1e-12).mean(),median=x.median(),
           shift=(a.gross>1e-12).mean(),down=(a.gross< -1e-12).mean(),
           std=x.std(),p05=x.quantile(.05),p95=x.quantile(.95),lower20=(x<=-.2).mean(),
           date_net=daily.mean(),date_win=(daily>1e-12).mean(),name_net=a.groupby("s").net.mean().mean(),
           net_liquid=x[~a.limit].mean())


def study(q,sets,prefix="",periods=PERIODS):
    barriers=isolated(q)
    rows=[];annual=[];by_day=[]
    for label,pair in sets.items():
        for side,z in zip((1,-1),pair):
            for n in HORIZONS:
                for period in periods:
                    ids=q.restrict(z,period)
                    a,counts=forward(q,barriers,ids,side,n,q.span(period)[1])
                    tag=dict(rule=label,side=side,horizon=n)
                    if not len(a):continue
                    rows.append(dict(**tag,period=period,**counts,**forward_stats(a)))
                    if period in ("full","old"):
                        by_day.append(a.assign(positive=a.net>1e-12).groupby("t").agg(
                            n=("net","size"),net=("net","mean"),win=("positive","mean")).reset_index().assign(**tag))
                        for y,part in a.groupby(q.years[a.t.to_numpy()]):
                            annual.append(dict(**tag,year=y,**forward_stats(part)))
        print(label,len(rows),flush=True)
    d=pd.DataFrame(rows)
    save(d,prefix+"directions");save(pd.DataFrame(annual),prefix+"by_year")
    pd.concat(by_day,ignore_index=True).to_parquet(OUT/(prefix+"by_day.parquet"),index=False)
    print(d.query("period=='test' and ((side==1 and horizon==20) or (side==-1 and horizon==60))")[
        "rule side n horizon win net date_net name_net".split()].round(4).to_string(index=False))


if __name__=="__main__":study(Study(),load_sets(True,True,True))
