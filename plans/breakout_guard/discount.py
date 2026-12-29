"""Discount buyback experiment. No same-close fills or current-day information for the order."""
from guard_accounts import *
from guard_features import get_features

DEST=OUT/"discount"
VARIANTS={"turn10":(.90,True,True),"cheap10":(.90,False,True),"uncapped10":(.90,True,False),
          "turn5":(.95,True,True),"turn0":(1.,True,True)}


def paths(begin,end):
    sizes=np.maximum(end-begin,0)
    rows=np.repeat(np.arange(len(begin)),sizes)
    today=begin[rows]+np.arange(len(rows))-np.repeat(np.cumsum(sizes)-sizes,sizes)
    return rows,today


def first_orders(m,b,new_high):
    """Scan only the cash segment after each eligible sale, stopping before normal recovery."""
    d=b.tape
    sel=np.flatnonzero(np.asarray(new_high)&~d.initial.to_numpy())
    s=d.s.to_numpy();sale=d.sold.to_numpy();back=d.back.to_numpy();price=d.exit_price.to_numpy()
    at,day=paths(sale[sel],back[sel]-1)
    j=sel[at];x=s[j]
    rank=m.rank(day,x)
    ready=m.valid(day,x)&(rank>FLOOR)&(rank<=RESET)
    stamps=day[:,None]-np.arange(5)
    bars=m.c[stamps,x[:,None]]
    strong=(day>=4)&m.valid(stamps,x[:,None]).all(1)&(bars[:,0]>bars[:,1]*1.000001)&(
            bars[:,0]>bars.mean(1)*1.000001)
    date=day+1
    open_px=m.o[date,x];free=(m.flag[date,x]&BUY)>0
    assert (date<back[j]).all() and (day>=sale[j]).all()
    for rule,(fraction,turn,cap) in VARIANTS.items():
        pos=back.copy()
        order=ready&(bars[:,0]/price[j]<=fraction+1.e-10)
        if turn:order&=strong
        ceiling=np.minimum(price[j]*fraction,bars[:,0]*1.01)
        fill=order&free
        if cap:fill&=open_px<ceiling*(1.-1.e-6)
        np.minimum.at(pos,j[fill],date[fill])
        attempted=order&(date<=pos[j])
        assert fill[attempted].sum()==(pos<back).sum()
        stats=dict(attempts=int(attempted.sum()),over=int((attempted&free&~fill).sum()),
                   blocked=int((attempted&~free).sum()),orders=int((pos<back).sum()))
        yield rule,pos,stats


def transactions(m,b,plan,hot):
    d=b.tape
    a=np.flatnonzero(plan.chosen)
    p=d.iloc[a].copy()
    s=p.s.to_numpy();t=plan.back[a];u=p.back.to_numpy()
    price=m.o[t,s]
    j,day=paths(t,u)
    good=m.valid(day,s[j])
    dip=np.minimum(p.in_price.to_numpy()/price-1,0.)
    np.minimum.at(dip,j[good],m.c[day[good],s[j[good]]]/price[j[good]]-1)
    p["symbol"]=m.symbol[s];p["name"]=m.names[s];p["hot"]=hot[a]
    p["fill"]=t;p["new_px"]=price;p["last_close"]=m.c[t-1,s]
    p["prior_rank"]=m.rank(t-1,s)
    p["dip_after"]=dip;p["extra_log"]=plan.delta[a]
    p["alarm"]=m.days[p.signal.to_numpy()];p["exit_day"]=m.days[p.sold.to_numpy()];p["entry_day"]=m.days[t]
    p["old_day"]=np.where(p.closed,m.days[np.minimum(u,b.hi-1)],"")
    check=np.log(p.in_price.to_numpy()/price)
    check[~p.closed.to_numpy()]+=np.log((1.-FEE)/(1.+FEE))
    np.testing.assert_allclose(plan.delta[a],check,atol=1e-10)
    return p


def distributions(m,b,base,plan,prices,groups):
    rows=[]
    for name,mask in groups.items():
        z=paired_stats(b.tape,base,plan,mask)
        picked=paired_stats(b.tape,base,plan,mask&plan.chosen)
        g=prices.loc[mask[prices.index.to_numpy()]]
        done=g[g.closed];end=g[~g.closed]
        sums=g.groupby("fill").extra_log.agg(["sum","size"])
        values=np.zeros(b.hi-b.lo);weights=np.zeros_like(values)
        values[sums.index-b.lo]=sums["sum"];weights[sums.index-b.lo]=sums["size"]
        # A diagnostic rather than acceptance evidence. The observations may overlap.
        ci=inference(values,weights,120,boots=600)
        rows.append(dict(period=b.period,rule=plan.name,group=name,orders=len(g),dates=len(sums),
                    picked_protection=picked["protection"],picked_keep=picked["keep10"],
                    risk_after=(done.dip_after<=-.10+1.e-10).mean(),worse_rate=(done.extra_log< -1.e-10).mean(),
                    complete_median=done.extra_log.median(),pending=len(end),pending_mean=end.extra_log.mean(),
                    all_effect=ci["effect"],lo=ci.get("lo",np.nan),hi=ci.get("hi",np.nan),**z))
    return rows


def run(m,b,independent=True):
    f=get_features(b)
    base=make(m,b,"base");old,_=replay(m,b,base)
    strong=(f.new60&(f.r5>.10+1.e-10)&f.highday).to_numpy()
    focus={"break":f.new60.to_numpy(),"rapid":strong,"other":f.new60.to_numpy()&~strong}
    rows=[];accounts=[];meta=[]
    for rule,pos,stats_ in first_orders(m,b,f.new60):
        plan=make(m,b,rule,back=pos,mask=pos<b.tape.back.to_numpy(),action="restore")
        ledger=transactions(m,b,plan,strong)
        rows.extend(distributions(m,b,base,plan,ledger,focus))
        meta.append(dict(period=b.period,rule=rule,**stats_))
        if rule!="uncapped10":
            cutoff=VARIANTS[rule][0]
            assert (ledger.new_px<ledger.exit_price*cutoff*(1.-1.e-6)).all()
            if cutoff==.90:assert rows[-3]["down10_lost"]==0
        alt,_=replay(m,b,plan)
        for r in compare_accounts(old,alt):accounts.append(dict(period=b.period,rule=rule,**r))
        if rule=="turn10":
            save(ledger,"discount/"+b.period+"_fills")
            if independent:
                independent_audit(m,b,old,alt,ledger,accounts)
    print(b.period,"checked",len(b.tape),flush=True)
    return pd.DataFrame(rows),pd.DataFrame(accounts),pd.DataFrame(meta)


def independent_audit(m,b,old,alt,ledger,accounts):
    from discount_live import run_live
    for mode,table in (("base",old),("shadow",alt),("active",None)):
        day,events=run_live(m,b,mode)
        if table is not None:
            for col in ("s","first","cohort","ret","annual","dd","invest","sells"):
                np.testing.assert_allclose(day[col],table[col],atol=1.e-10,rtol=1.e-10,equal_nan=True)
            if mode=="base":assert not len(events)
            else:
                keys=["s","signal","sold","fill"]
                expected=ledger[keys].sort_values(keys).to_numpy()
                np.testing.assert_array_equal(events[keys].sort_values(keys).to_numpy(),expected)
        else:
            for r in compare_accounts(old,day):accounts.append(dict(period=b.period,rule="active",**r))
            save(events,"discount/"+b.period+"_active")


def study():
    m=Market();items=[]
    for key in ("dev","late","early","full"):items.append(run(m,reference(m,key)))
    for tag,x in zip(("summary","accounts","orders"),zip(*items)):
        save(pd.concat(x,ignore_index=True),"discount/"+tag)


if __name__=="__main__":
    with study_command(DEST):study()
