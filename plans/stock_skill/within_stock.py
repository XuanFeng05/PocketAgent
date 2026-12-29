"""Hold ticker identity constant and retain market dates for uncertainty estimates."""
from alert_review import *

NAMES=list(MODELS)+["Self"]


def rows():
    cols=["model","side","t","s","r20","m20","near"]
    a=pd.concat([pd.read_parquet(OUT/(file+".parquet"),columns=cols) for file in ("signals","own")],ignore_index=True)
    return a[a.r20.notna()].reset_index(drop=True)


def reusable(q,p,side):
    lo,hi=q.span("test");H=load("history")
    R=np.full((hi-lo-20,q.S),np.nan)
    for t in range(lo,hi-20):
        s=np.flatnonzero(np.isfinite(H[t-lo,:,2]))
        R[t-lo,s]=marks(p,t,s,20,side)[2]
    return R


def other_days(y,t,s,exclude=20,minimum=40):
    """Other dates within a stock-year, after dropping all overlapping windows."""
    finite=np.isfinite(y)
    left=np.maximum(t-exclude,0);right=np.minimum(len(y),t+exclude+1)
    def outside(x):
        a=np.empty((len(x)+1,x.shape[1]),float)
        a[0]=0;np.cumsum(x,axis=0,out=a[1:])
        return a[-1,s]-a[right,s]+a[left,s]
    n=outside(finite)
    return safe(outside(np.where(finite,y,0.)),np.where(n>=minimum,n,0)),n


def orthogonal(y,valid):
    """Residual from stock and date fixed effects, applied to one year at a time."""
    x=np.where(valid,y,0.).astype(float)
    n0=valid.sum(0).clip(min=1);n1=valid.sum(1).clip(min=1)
    for _ in range(120):
        x-=x.sum(0)/n0
        x[~valid]=0
        x-=(x.sum(1)/n1)[:,None]
        x[~valid]=0
        if np.max(abs(x.sum(0)/n0))<1.e-10:break
    assert np.max(abs(x.sum(0)/n0))<1.e-8
    return x


def fixed_effects(v,y,treated,common=None):
    if common is None:common=orthogonal(y,v)
    z=orthogonal(treated,v)
    return np.column_stack([(common*z).sum(1),(z*z).sum(1),v.sum(1),(v&treated).sum(1)])


def regression(stats):
    a,b,n,count=stats.T
    estimate=a.sum()/b.sum()
    impact=estimate+len(b)*(a-estimate*b)/b.sum()
    e=hac(impact,40)
    return dict(**e,n=int(n.sum()),treated=int(count.sum()))


def run(q):
    lo,hi=q.span("test");p=panel();H=load("history")
    all_rows=rows();all_rows["peer_diff"]=all_rows.side*(all_rows.r20-all_rows.near)
    all_rows["mkt_diff"]=all_rows.side*(all_rows.r20-all_rows.m20)
    all_rows["net"]=np.where(all_rows.side==1,profit(1,all_rows.r20+1),profit(-1,all_rows.r20+1))
    all_rows["win"]=all_rows.net>0
    table=[];micro=[];clock=[];summary=[]
    yy=q.years[lo:hi-20]
    for side in SIDES:
        R=reusable(q,p,side)
        daily_mkt=np.nanmean(R,axis=1)
        d=all_rows[all_rows.side==side].copy().reset_index(drop=True)
        np.testing.assert_allclose(d.r20,R[d.t-lo,d.s],atol=1.e-10)
        np.testing.assert_allclose(d.m20,daily_mkt[d.t-lo],atol=1.e-10)
        arr=np.zeros((len(NAMES),len(R),4));tests=np.full((len(d),5),np.nan)
        for yr in np.unique(yy):
            i=np.flatnonzero(yy==yr);a=i[0];b=i[-1]+1
            Y=R[a:b];V=np.isfinite(Y);M=daily_mkt[a:b]
            Q=Y-M[:,None]
            common=orthogonal(Y,V)
            for k,model in enumerate(NAMES):
                rank=H[a:b,:,k];tail=rank>=.9 if side==1 else rank<=.1
                ok=V if k!=4 else V&np.isfinite(rank)
                row=d[(d.t>=a+lo)&(d.t<b+lo)&(d.model==k)]
                t=row.t.to_numpy()-a-lo;s=row.s.to_numpy()
                treated=np.zeros_like(V);treated[t,s]=True
                assert np.all(tail[t,s]&ok[t,s])
                # Primary FE control group is every other scored observation in the same year.
                arr[k,a:b]=fixed_effects(ok,side*Y,treated,side*common if k!=4 else None)
                price,N=other_days(np.where(ok,Y,np.nan),t,s)
                outside,_=other_days(np.where(ok,Q,np.nan),t,s)
                no_tail,n0=other_days(np.where(ok&~tail,Q,np.nan),t,s)
                tests[row.index]=np.column_stack([price,N,outside,no_tail,n0])
            print("FE",side,yr,flush=True)
        d[["other","count","other_rel","plain_rel","n_pure"]]=tests
        d["same"]=side*(d.r20-d.other)
        d["within"]=d.mkt_diff-side*d.other_rel
        d["plain"]=d.mkt_diff-side*d.plain_rel
        for k,model in enumerate(NAMES):
            r=d[d.model==k]
            for period in PERIODS:
                a,b=q.span(period);b-=20
                e=r[(r.t>=a)&(r.t<b)]
                # The full stock-year FE was fitted separately within each calendar year.
                # Partial years are used for yearly output only, not split midyear here.
                if period in ("test","middle","late"):
                    sl=(yy>=q.years[a])&(yy<=q.years[b-1])
                    table.append(dict(model=model,side=side,period=period,**regression(arr[k,sl])))
                for col in ["same","within","plain"]:
                    val=e[col].to_numpy()
                    series=daily(e.t.to_numpy(),val,a,b)
                    stat=interval(series,40,period=="test")
                    summary.append(dict(model=model,side=side,period=period,comparison=col,
                               n=len(e),valid=int(np.isfinite(val).sum()),trade_mean=np.nanmean(val),**stat))
                g=e.groupby("s").agg(n=("net","size"),win=("win","mean"),ret=("net","mean"),change=("r20","mean"),
                    mkt=("mkt_diff","mean"),peer=("peer_diff","mean"),same=("same","mean"),within=("within","mean"),
                    plain=("plain","mean"),tested=("within","count"),worst=("net","min")).reset_index()
                g["symbol"]=q.stocks.symbol.to_numpy()[g.s]
                g["name"]=q.stocks.name.to_numpy()[g.s]
                micro.append(g.assign(model=model,side=side,period=period))
            for year in np.unique(yy):
                sl=yy==year
                if not arr[k,sl,3].sum():continue
                table.append(dict(model=model,side=side,period=str(year),**regression(arr[k,sl])))
        clock.append(d)
        del R
    out=pd.DataFrame(summary);g=pd.concat(micro,ignore_index=True)
    save(out,"within");save(pd.DataFrame(table),"fixed_effects")
    per=g.query("period=='test'").copy()
    per.to_parquet(OUT/"stock_metrics.parquet",index=False)
    save(per[per.model=="C"],"per_stock")
    fractions=[]
    for (model,side,period),p in g.groupby(["model","side","period"]):
        for minimum in (1,5,10,20):
            w=p[p.tested>=minimum]
            if w.empty:continue
            e=dict(model=model,side=side,period=period,minimum=minimum,n=len(w))
            for col in ["win","ret","mkt","peer","same","within","plain"]:
                a=w[col].dropna()
                e.update({col+"_share":(a>0).mean(),col+"_median":a.median(),col+"_mean":a.mean()})
            fractions.append(e)
    save(pd.DataFrame(fractions),"fractions")
    pd.concat(clock,ignore_index=True).to_parquet(OUT/"counterfactuals.parquet",index=False)
    print(out.query("period=='test' and comparison=='within'")[["model","side","n","valid","diff","lo","hi"]].round(5).to_string(index=False))


if __name__=="__main__":run(Study())
