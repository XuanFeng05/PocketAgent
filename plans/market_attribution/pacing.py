"""Delay additions only. No outcome from a future date may change the admission clock."""
from cash_clock import *

NAMES={"none":"原节奏","gap2":"至少隔 2 日","gap4":"至少隔 4 日","gap5":"至少隔 5 日",
       "once":"20 日一次","up":"上涨占比回升","half":"上涨股票至少一半",
       "less":"EMA26 下方占比回落","green":"市场日均涨跌为正","profit":"最近一批仍持有部分不亏"}


def acceptable(t,last,held,release,P,f,key,fee=.001):
    if key=="none" or t-last>20:return True
    if key.startswith("gap"):return t-last>=int(key[3:])
    if key=="once":return t-last>=20
    if key=="up":return f.inc.iat[t]>f.inc.iat[t-1]
    if key=="half":return f.inc.iat[t]>=.5
    if key=="less":return f.below.iat[t]<f.below.iat[t-1]
    if key=="green":return f.ret.iat[t]>0
    if key=="profit":
        s=held[release>t]
        if len(s)==0:return True
        ratio=P["close"][t,s]/P["open"][last+1,s]
        return profit(1,ratio,fee).mean()>=0.
    raise ValueError(key)


def main():
    q,x=inputs();f=read("market_daily");P=panel()
    base=definitions(f)
    rows=[];tracks=[];batches=[];yearly=[]
    for p in DATES:
        lo,hi=q.span(p)
        book=Book(q,P,x,p)
        for key in ("always","weak80"):
            allow=base[key]
            for limit in (1,5):
                for fee in ([.001,.003] if p in ("test","full") else [.001]):
                    for method,desc in NAMES.items():
                        def gate(t,last,s,until):
                            return acceptable(t,last,s,until,P,f,method,fee)
                        out,b,nav,m,risk=book.apply(allow,5,fee,min_names=limit,guard=gate)
                        if method=="none":ref=out.copy();benchmark=nav.copy()
                        whole=ref["average_alloc"]
                        ratio=min(1.,out["average_alloc"]/whole) if whole>0 else 0
                        simple=performance(q,p,1.+ratio*(benchmark-1.))
                        info=dict(period=p,key=key,bound=limit,method=method,cost=fee)
                        rows.append(dict(**info,name=desc,**out,base_annual=ref["annual"],base_dd=ref["mdd"],
                            delta=out["annual"]-ref["annual"],dd_delta=out["mdd"]-ref["mdd"],
                            equal_invest=ratio,alternative=simple["annual"],alt_dd=simple["mdd"]))
                        if fee==.001 and p in ("test","full","early"):
                            if method in ("none","gap4","up","profit","half","gap2"):
                                tracks.append(pd.DataFrame(dict(**info,t=np.arange(lo,hi),date=q.days[lo:hi],
                                                   nav=nav,market=m,active=risk)))
                                batches.append(b.assign(**info))
                            for y in np.unique(q.years[lo:hi]):
                                idx=np.flatnonzero(q.years[lo:hi]==y)
                                a=max(0,idx[0]-1)
                                yearly.append(dict(**info,year=y,ret=nav[idx[-1]]/nav[a]-1.,
                                        dd=drawdown(nav[a:idx[-1]+1])[0]))
        save(pd.DataFrame(rows),"pace")
        print(p,len(rows),flush=True)
        del book
    d=pd.DataFrame(rows)
    save(pd.concat(batches,ignore_index=True),"pace_batches")
    pd.concat(tracks,ignore_index=True).to_parquet(OUT/"pace_paths.parquet",index=False)
    save(pd.DataFrame(yearly),"pace_years")
    print(d.query("period=='test' and key=='weak80' and bound==5 and cost==.001")[
          "method batches annual mdd no_buy alternative alt_dd peak trough".split()].round(4).to_string(index=False))


if __name__=="__main__":main()
