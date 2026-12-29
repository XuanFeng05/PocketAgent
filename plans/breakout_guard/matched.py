"""Pair on the original date; exchange treatments, not the stocks or original recovery dates."""
from guard_accounts import *
from guard_features import get_features
from policies import offers


def candidate_evaluation(m,b,f):
    d=b.tape
    eligible=~d.initial.to_numpy()
    candidates=list(offers(m,b,f,["base","twin","close_vol","weak10","quiet5","close_weak"]))
    ref,twin,close,late,quiet,wick=candidates
    late_gate=late.chosen[eligible]
    close_gate=close.chosen[eligible]
    combined=np.where(late_gate,late.all_delta[eligible],
                       np.where(close_gate,close.all_delta[eligible],0.))
    np.testing.assert_allclose(combined,twin.delta[eligible],atol=1.e-11)
    t=d.signal.to_numpy()[eligible]-b.lo
    board=f.board.to_numpy()[eligible]
    volatility=f.atrp.to_numpy()[eligible]
    advance=f.r5.to_numpy()[eligible]
    table=[]
    grouped={"date":t,"date_board":t*3+board,
        "style":((t*3+board)*3+np.searchsorted([0.,.10],advance))*2+(volatility>.045)}
    rows=[]
    for rule,arm in [("twin",[(late_gate,late.all_delta[eligible]),(close_gate&~late_gate,close.all_delta[eligible])]),
                     ("close_vol",[(close_gate,close.all_delta[eligible])]),
                     ("weak10",[(late_gate,late.all_delta[eligible])]),
                     ("quiet5",[(quiet.chosen[eligible],quiet.all_delta[eligible])]),
                     ("close_weak",[(wick.chosen[eligible],wick.all_delta[eligible])])]:
        sel=np.add.reduce([gate.astype(int) for gate,v in arm])
        assert sel.max()<=1
        observed=np.add.reduce([gate*v for gate,v in arm])
        y=observed[sel==1]
        dates=d.signal.to_numpy()[eligible][sel==1]
        year=m.years[dates]
        byday=pd.Series(y).groupby(dates).mean()
        aggregate=pd.Series(y).groupby(dates).sum()
        # Difference between equally weighted sales, active days, and years.
        byyear=pd.Series(y).groupby(year).mean()
        top=np.sort(y)[::-1];k=max(1,int(np.ceil(.01*len(top))))
        rows.append(dict(period=b.period,rule=rule,n=len(y),per=y.mean(),median=np.median(np.expm1(y)),
            better=(y>1.e-10).mean(),worse=(y< -1.e-10).mean(),
            unchanged=(abs(y)<=1.e-10).mean(),same_date=byday.mean(),biggest_date=m.days[aggregate.idxmax()],
            no_biggest=(y.sum()-aggregate.max())/(len(y)-(dates==aggregate.idxmax()).sum()),
            worst_date=m.days[aggregate.idxmin()],trimmed=np.mean(top[k:-k]),no_top_pct=np.mean(top[k:]),
            positive_years=(byyear>0.).sum(),yr_total=len(byyear),low_year=byyear.min(),
            drop_best_year=(byyear.sum()-byyear.max())/max(len(byyear)-1,1)))
        for label,keys in grouped.items():
            counts=np.bincount(keys);expected=np.zeros(len(keys));changeable=np.zeros(len(keys),bool)
            for gate,v in arm:
                u=np.bincount(keys,weights=gate.astype(float))
                avg=np.bincount(keys,weights=v)[keys]/counts[keys]
                expected+=gate*avg
                changeable|=gate&(u[keys]<counts[keys])
            stop=b.hi-b.lo
            numer=np.bincount(t,weights=observed-expected,minlength=stop)
            denom=np.bincount(t,weights=sel,minlength=stop)
            est=inference(numer,denom,boots=5000)
            table.append(dict(period=b.period,rule=rule,matching=label,variable=int(changeable.sum()),
               observed=y.mean(),control=expected.sum()/len(y),**est))
    return pd.DataFrame(table),pd.DataFrame(rows)


def focus(m):
    d=pd.read_parquet(OUT/"full_base.parquet")
    features=pd.read_parquet(OUT/"full_features.parquet")
    y=pd.read_parquet(OUT/"full_outcomes.parquet")
    orders=pd.read_parquet(OUT/"full/ledgers.parquet")
    stats=[]
    prices=[]
    for k in ("base","twin","close_vol","weak10","severe","triple","skip60"):
        v=orders[orders.policy==k].reset_index(drop=True)
        assert np.array_equal(d.signal,v.t)
        sold=v.out.to_numpy();names=d.s.to_numpy()
        sold_price=m.o[np.minimum(sold,m.n-1),names]
        later=v.close.to_numpy()
        sold_price[later]=m.c[sold[later],names[later]]
        sold_price[sold>=v.back.to_numpy()]=np.nan
        prices.append(pd.DataFrame({k+"_date":np.where(sold>=v.back.to_numpy(),"",m.days[np.minimum(sold,m.n-1)]),
           k+"_sell":sold_price,k+"_closing":later,k+"_back":np.where(v.back==m.n,"",m.days[np.minimum(v.back,m.n-1)]),
           k+"_new_change":v.change.to_numpy(),k+"_additional_shares":np.expm1(v.delta),k+"_selected":v.chosen}))
        for seg,keep in {"all":~d.initial,"hot":(features.r5>.05+1.e-10)&~d.initial,
                       "break60":features.new60&~d.initial,"hot_break":features.new60&(features.r5>.10+1.e-10)&features.highday&~d.initial,
                       "others":(features.r5<=.05+1.e-10)&~d.initial,"soft":(features.bias<0)&~d.initial}.items():
            ok=keep&d.closed;selected=ok&v.chosen
            a=np.maximum(-np.log(d.exit_price[ok]/d.in_price[ok]*.999/1.001),0.)
            z=np.maximum(-v.share_log[ok],0.)
            stats.append(dict(rule=k,group=seg,n=ok.sum(),selected=selected.sum(),saved_pain=a.sum()-z.sum(),
                pain_reduction=1-z.sum()/a.sum() if a.sum() else np.nan,
                delta=v.delta[ok].sum(),up20_before=(d.change[ok]>=.2-1.e-10).sum(),
                up20=(v.change[ok]>=.2-1.e-10).sum(),
                down10_before=(d.change[ok]<=-.1+1.e-10).sum(),down10=(v.change[ok]<=-.1+1.e-10).sum()))
    save(pd.DataFrame(stats),"where_helped")
    combined=pd.concat([pd.DataFrame(dict(s=d.s,symbol=m.symbol[d.s.to_numpy()],name=m.names[d.s.to_numpy()],
        alarm=m.days[d.signal.to_numpy()],rank=d.score,initial=d.initial,closed=d.closed,wait=d.span,
        entry_price=d.in_price)),features[["new60","lock","clv","r5","r20","vol","bias","below"]],
        y[["f5","f20","f60","run60","fail60","mae60","mfe60"]],*prices],axis=1)
    combined.to_parquet(OUT/"comparison.parquet",index=False)
    names=["002230.SZ","002290.SZ","603239.SH","000572.SZ","600570.SH","300466.SZ"]
    save(combined[combined.symbol.isin(names)],"case_sales")


def breadth_results():
    a=pd.read_parquet(OUT/"full/trades.parquet")
    q=Study()
    data=[]
    for role in ["base","twin","close_vol","weak10","severe","triple","skip60","quiet5"]:
        x=a[a.rule==role].sort_values("s").set_index("s")
        values=x[["annual","dd","ret","invest","sells"]].add_prefix(role+"_")
        data.append(values)
    v=pd.concat(data,axis=1)
    base=a[a.rule=="base"].set_index("s").loc[v.index]
    records=pd.DataFrame(dict(symbol=q.stocks.symbol.to_numpy()[v.index],name=q.stocks.name.to_numpy()[v.index],
                       start=q.days[base["first"].to_numpy()],inception=base.cohort,quoted=base.mark_ok,
                       ann_delta=v.twin_annual-v.base_annual,dd_delta=v.twin_dd-v.base_dd),index=v.index)
    save(pd.concat([records,v],axis=1).round(8),"per_name")


if __name__=="__main__":
    with study_command(OUT):
        m=Market()
        stats=[]
        for name in ("dev","late","early","full"):
            b=reference(m,name)
            stats.append(candidate_evaluation(m,b,get_features(b)))
        a,d=(pd.concat(items,ignore_index=True) for items in zip(*stats))
        save(a,"matched_quotas");save(d,"influence")
        focus(m);breadth_results()
        print(a.query("period=='late'")[["rule","matching","n","variable","observed","control","effect","lo","hi"]].round(5).to_string(index=False))
