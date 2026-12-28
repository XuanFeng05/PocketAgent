"""Actual invested notionals; no re-ranking or hindsight stock replacement."""
from cash_clock import *
from match_universe import on_clock


def collect(q,P,x):
    rules=definitions(read("market_daily"));stats=[];traces=[];names=[]
    previous=read("capital").query("cost==.001")
    for p in ["test","early","late","full","middle","old"]:
        book=Book(q,P,x,p)
        for key in ["always","weak80","dual","dual_up","streak","drop"]:
            for k in ([1,5,20] if p=="test" and key in ("always","weak80") else [5]):
                for bound in [1,5,10,20]:
                    tag=dict(period=p,key=key,slots=k,capacity=bound)
                    y,t,nav,tw,_=book.apply(rules[key],k,trace=True,min_names=bound)
                    if bound==1:
                        ref=previous[(previous.key==key)&(previous.period==p)&(previous.slots==k)].iloc[0]
                        np.testing.assert_allclose([y["end"],y["mdd"]],[ref.end,ref.mdd],atol=1e-12)
                    if t.empty:continue
                    contribution=t.stock*t.principal;common=t.market*t.principal
                    np.testing.assert_allclose(contribution.sum(),y["total"],atol=1e-11)
                    np.testing.assert_allclose((t.market*t.twin_principal).sum(),y["market_total"],atol=1e-11)
                    small=t.fillna(0)["fill"]<5
                    stats.append(dict(**tag,**y,market_credit=common.sum(),picked=contribution.sum()-common.sum(),
                       share=common.sum()/y["total"] if y["total"]>1.e-5 else np.nan,
                       small_n=small.sum(),small_gain=contribution[small].sum(),small_market=common[small].sum(),
                       max_name=float((t.principal/np.maximum(t.requested,bound)).max()),
                       small_credit=(contribution[small].sum()-common[small].sum())))
                    if k==5 and key in ("always","weak80") and bound in (1,5) and p in ("test","full"):
                        traces.append(t.drop(columns=["ids"]).assign(**tag))
                        for r in t.itertuples():
                            names.append(pd.DataFrame(dict(id=r.ids,per_name=r.principal/max(r.requested,bound),
                                date=r.date,batch_size=r.requested,**tag)))
        print("capacity",p,flush=True)
        del book
    s=pd.DataFrame(stats)
    save(s,"capacity");save(pd.concat(traces,ignore_index=True),"dollars")
    expo=pd.concat(names,ignore_index=True)
    expo.to_parquet(OUT/"financed_ids.parquet",index=False)
    print(s.query("period=='test' and slots==5 and key in ['always','weak80']")[
         "key capacity batches annual mdd total share small_n small_gain small_credit".split()].round(4).to_string(index=False),flush=True)


def match(q,P,x):
    ledger=pd.read_parquet(OUT/"financed_ids.parquet")
    existing=pd.read_parquet(OUT/"attributed.parquet")
    arms=[]
    for p,g in ledger.groupby("period"):
        offers=load_legs(p)
        original=existing[(existing.period==p)&(existing.side==1)].set_index("id")
        f=offers[(offers.side==1)&offers.id.isin(g.id)].copy().sort_values("id")
        y=original.reindex(f.id)[["market","near","distance","style","non_signals","dip_out"]].copy()
        extra=f[~f.id.isin(original.index)]
        groups=x.z[x.d==1]
        for (t,end,style),z in extra.groupby(["signal","mark","style"]):
            triggered=np.isin(np.arange(q.S,dtype=int)*q.T+t,groups)
            detail=on_clock(q,P,t,end,int(style=="open"),1,z.s.to_numpy(),triggered).rename(columns={"market_check":"market"})
            y.loc[z.id.to_numpy()]=detail[y.columns].to_numpy()
        merged=g.merge(f[["id","s","signal","net","mark","style"]].rename(columns={"style":"how"}),on="id",
                       validate="many_to_one").merge(y.reset_index(),on="id",validate="many_to_one")
        assert len(merged)==len(g)
        arms.append(merged)
    data=pd.concat(arms,ignore_index=True)
    data.to_parquet(OUT/"matched_dollars.parquet",index=False)
    result=[]
    for (p,key,cap),group in data.groupby(["period","key","capacity"]):
        for control in ["market","near","style","non_signals","dip_out","close"]:
            score="near" if control=="close" else control
            valid=group[score].notna()
            if control=="close":valid&=group.distance<=.1
            y=group[valid];weight=y.per_name
            ref=np.sum(y[score]*weight)
            value=np.sum(y.net*weight)
            result.append(dict(period=p,key=key,capacity=cap,control=control,matched=len(y),n=len(group),
                       coverage=weight.sum()/group.per_name.sum(),market=ref,stock=value,selection=value-ref,
                       share=ref/value if value>1e-6 else np.nan))
    r=pd.DataFrame(result);save(r,"matched_capital")
    print(r.query("period=='test' and key=='always'").round(4).to_string(index=False))


if __name__=="__main__":
    q,x=inputs();P=panel()
    if "--match-only" not in sys.argv:collect(q,P,x)
    match(q,P,x)
