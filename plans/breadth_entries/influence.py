"""Influence of a few major years/dates, repeated issuers and extreme returns."""
from archive import np,pd,Market,OUT,HORIZONS
from market import anchors,market
from engine import dates
from dense import picks
from risk import horizon
from session_limits import guard


def describe(group):
    v=group.ret.to_numpy()
    if not len(group):return dict(n=0)
    x=group.market.to_numpy()
    return dict(n=len(v),ret=v.mean(),base=x.mean(),edge=np.mean(v-x),win=group.wins.mean(),
        median=np.median(v),beat=np.mean(v>x),hit=np.mean(v>0),worst=v.min(),best=v.max())


def calendar_test(df,period,h):
    d=df[(df.period==period)&(df.h==h)&(df.group=="discount_q")]
    d=d.merge(df[(df.period==period)&(df.h==h)&(df.group=="market")][["t","carry"]].rename(columns={"carry":"market"}),
              on="t",validate="one_to_one")
    d["ret"]=d.carry
    d["relative"]=d.ret-d.market
    day=pd.to_datetime(d.date)
    for label,group in [
        ("all",d),("omit_best_return",d.drop(index=d.ret.idxmax())),
        ("omit_three_returns",d.drop(index=d.nlargest(3,"ret").index)),
        ("omit_three_edges",d.drop(index=d.nlargest(3,"relative").index)),
        ("omit_top_quarter",d.drop(index=d.nlargest(int(len(d)*.25),"relative").index)),
        ("nonholiday",d[~(((day.dt.month==1)&(day.dt.day>=15))|
            (day.dt.month==2)|((day.dt.month==3)&(day.dt.day<=15))|
            ((day.dt.month==9)&(day.dt.day>=20))|((day.dt.month==10)&(day.dt.day<=20)))]),
        ("omit_2015_2016_2020_2024",d[~day.dt.year.isin([2015,2016,2020,2024])]),
        ("omit_2008",d[day.dt.year!=2008]),("omit_2024",d[day.dt.year!=2024]),
        ("same_year_weight",d.groupby(day.dt.year)[["ret","market","wins"]].mean()),
        ("market_down",d[d.market<0]),("market_up",d[d.market>=0])]:
        yield dict(period=period,h=h,test=label,**describe(group))
    for name,field in [("edge","relative"),("raw","ret")]:
        a=d[field].sort_values(ascending=False)
        losses=np.nonzero((a.sum()-a.cumsum()<=0).to_numpy())[0]
        yield dict(period=period,h=h,test="remove_until_nonpositive_"+name,n=int(losses[0]+1) if len(losses) else len(a))


def distribution(s,t,h):
    m=s[0];f=s[1]
    path=horizon(m,t,h)[0][-1]
    a=m.bar[t]
    z=picks(m,t)["discount_q"]
    if not z.any():return
    u=a["valid"]>0
    b=path[u]
    actual=path[z]
    for label,x,y in [
        ("carry",actual,b),
        ("clip10",actual.clip(-.1,.1),b.clip(-.1,.1)),
        ("clip20",actual.clip(-.2,.2),b.clip(-.2,.2)),
        ("clip30",actual.clip(-.3,.3),b.clip(-.3,.3)),
        ("drop_1",np.sort(actual)[:-1],b),
        ("trim_1pct",np.sort(actual)[:max(1,int(len(actual)*.99))],np.sort(b)[:int(len(b)*.99)]),
        ("trim_5pct",np.sort(actual)[:max(1,int(len(actual)*.95))],np.sort(b)[:int(len(b)*.95)]),
        ("median",np.array([np.median(actual)]),np.array([np.median(b)]))]:
        if not len(x) or not len(y):continue
        yield dict(t=t,date=m.days[t],h=h,method=label,n=len(x),ret=x.mean(),market=y.mean(),
                   edge=x.mean()-y.mean(),beat=int(x.mean()>y.mean()),hit=int(x.mean()>0))


def run():
    m=Market();f=market(m)
    df=pd.read_csv(OUT/"risk_events.csv").query("gate=='dual'")
    rows=[];rank=[];stocks=[]
    for p in ("full","old","recent"):
        for h in HORIZONS:
            rows.extend(calendar_test(df,p,h))
            for t in anchors(f,*dates(m,p),h,0,"dual"):
                guard()
                rank.extend(dict(period=p,**q) for q in distribution((m,f),t,h))
            print(p,h,flush=True)
    pd.DataFrame(rows).to_csv(OUT/"influence.csv",index=False)
    q=pd.DataFrame(rank)
    q.groupby(["period","h","method"]).mean(numeric_only=True).reset_index().to_csv(OUT/"tails.csv",index=False)
    names=pd.read_csv(OUT/"members_all.csv")
    for (period,h),g in names[names.status=="priced"].groupby(["period","h"]):
        per=g.groupby("symbol").ret.agg(["mean","size"])
        stocks.append(dict(period=period,h=h,n=len(g),names=len(per),one=(per["size"]==1).sum(),
            max_times=per["size"].max(),aggregate_win=g.ret.gt(0).mean(),aggregate_ret=g.ret.mean(),
            ticker_mean=per["mean"].mean(),ticker_median=per["mean"].median(),
            ticker_win=per["mean"].gt(0).mean(),issuer_concentration=per["size"].nlargest(20).sum()/len(g)))
    pd.DataFrame(stocks).to_csv(OUT/"ticker_weights.csv",index=False)


if __name__=="__main__":run()
