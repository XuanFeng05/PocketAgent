"""Single-name paths from first eligible open, no year-end sales or reset of pending orders."""
from accounts import *
from sensitivity import MAIN


def participation(q,p,h):
    lo,hi=q.span("test")
    valid=np.isfinite(h[:-1,:,2])&((p["flag"][lo+1:hi]&BUY)!=0)
    valid&=p["barrier"][lo:hi-1]==p["barrier"][lo+1:hi]
    s=np.flatnonzero(valid.any(0))
    first=lo+1+np.argmax(valid[:,s],0)
    first_gap=p["barrier"][first,s]
    clean=first_gap==p["barrier"][hi-1,s]
    return s,first,clean


def continuous(q,rules=MAIN,fee=.001,name="continuous",collect=True,decision=position_signal):
    p=panel();h=load("history");d=load("delta");c=calendar(q)
    lo,hi=q.span("test")
    s,first,ok=participation(q,p,h)
    excluded=pd.DataFrame(dict(s=s[~ok],start=q.days[first[~ok]],first_cohort=first[~ok]==lo+1))
    save(excluded,name+"_quarantine")
    s=s[ok];first=first[ok]
    duration=hi-first
    long_term=first==lo+1
    below=c.below.to_numpy();gate=c.gate.to_numpy(bool)
    book=Accounts(len(s),rules,fee)
    labels=[r.label for r in rules];ridx=labels.index("C_avoid")
    activity=[];curves=[];milestones=[]
    years=(np.datetime64(q.days[hi-1])-np.asarray(q.days[first],dtype="datetime64[D]")).astype(float)/365.2425
    for t in range(lo+1,hi):
        live=t>=first
        j=t-1-lo;r=ranking(j,s,h,d)
        b,w=decision(r,rules,below[t-1],gate[t-1])
        b&=live;w&=live
        op=p["open"][t,s];cl=p["close"][t,s]
        if collect:
            alert=w[ridx]&(t>=book.sell_after[ridx])
            before=book.shares[ridx]>0
        # For stocks not yet listed, no position exists and all marks are neutral.
        value=book.step(t,op,np.where(live,cl,1.),p["flag"][t,s],b,w,t==first,r["C"])
        if collect:
            row=book.shares[ridx]>0
            # Store every actionable risk alert and its trade dates separately.
            status=np.zeros(len(s),"i1")
            status[alert]=1
            status[before&~row]=2
            status[~before&row&(t>first)]=3
            status[alert&~row&(t==first)]=4
            at=status!=0
            if at.any():
                activity.append(pd.DataFrame(dict(t=t,s=s[at],event=status[at],alert=alert[at],
                    price=np.where((status==3)&(book.skip_to[ridx]==t),cl,op)[at],
                    at_close=((status==3)&(book.skip_to[ridx]==t))[at],
                    due=book.skip_to[ridx,at],nav=value[ridx,at])))
            amt=value[:,long_term]
            curves.append(pd.DataFrame(dict(t=t,rule=labels,mean=amt.mean(1),
                         active=book.day_held[:,long_term].mean(1))))
            if t==hi-1 or q.years[t+1]!=q.years[t]:
                for i,label in enumerate(labels):
                    if label not in ("C_avoid","hold","C_protect","C_buy","b80","panic"):continue
                    milestones.append(pd.DataFrame(dict(t=t,s=s[live],rule=label,nav=value[i,live])))
        if (t-lo)%400==0:print(name,t-lo,flush=True)
    compare=p["close"][hi-1,s]/p["open"][first,s]*(1-fee)/(1+fee)
    np.testing.assert_allclose(value[0],compare,rtol=1.e-10)
    result=book.details(value);result["exposure"]=book.exposure/duration
    frames=[]
    for k,label in enumerate(labels):
        cg=np.where(years>=1.,np.expm1(np.log(value[k])/np.maximum(years,1.)),np.nan)
        base=np.where(years>=1.,np.expm1(np.log(value[0])/np.maximum(years,1.)),np.nan)
        frames.append(pd.DataFrame(dict(s=s,symbol=q.stocks.symbol.to_numpy()[s],
             name=q.stocks.name.to_numpy()[s],rule=label,first=first,start=q.days[first],
             years=years,cohort=long_term,base=value[0]-1,annual=cg,base_annual=base,base_dd=book.dd[0],
             quote_end=(p["flag"][hi-1,s]&VALID)>0,open_end=(p["flag"][hi-1,s]&SELL_C)>0,
             **{field:y[k] for field,y in result.items()})))
    a=pd.concat(frames,ignore_index=True)
    if collect:
        f=pd.concat(curves,ignore_index=True)
        f["date"]=q.days[f.t.to_numpy()]
        save(f,name+"_path")
        pd.concat(milestones,ignore_index=True).to_parquet(OUT/(name+"_year_ends.parquet"),index=False)
        pd.concat(activity,ignore_index=True).to_parquet(OUT/(name+"_activity.parquet"),index=False)
        a.to_parquet(OUT/(name+".parquet"),index=False)
        save(a[a.rule.isin(["hold","C_avoid"])],name+"_stocks")
    stats=[]
    for group,key in [("initial",a.cohort),("multi",a.years>=3),("after",~a.cohort&(a.years>=3))]:
        for rule,u in a[key].groupby("rule"):
            z=u.annual-u.base_annual
            v=u.dd-u.base_dd
            item=dict(group=group,rule=rule,n=len(u),cagr_avg=u.annual.mean(),cagr_med=u.annual.median(),
                  base_med=u.base_annual.median(),positive=(u.ret>1.e-10).mean(),
                  beat=(z>1.e-10).mean(),lose=(z< -1.e-10).mean(),edge=z.mean(),med_diff=z.median(),
                  improve=(v>1.e-10).mean(),draw_avg=u.dd.mean(),draw_med=u.dd.median(),
                  draw_pass=(u.dd>=-.15).mean(),joint=((u.dd>=-.15)&(u.annual>=.2)).mean(),
                  invest=u.exposure.mean(),end_lock=(u.held&~u.open_end).sum(),
                  end_stale=(u.held&~u.quote_end).sum(),gain20=(u.annual>=.20).mean(),
                  trim=z.clip(-.2,.2).mean(),trades_year=(u.buys/u.years).mean())
            if group=="initial":
                item["pooled_annual"]=(1+u.ret.mean())**(1/u.years.iloc[0])-1
                if collect:
                    nav=f[f.rule==rule]["mean"].to_numpy()
                    item["pooled_dd"]=(nav/np.maximum.accumulate(np.maximum(nav,1))-1).min()
            stats.append(item)
    summary=pd.DataFrame(stats)
    save(summary,name+"_summary")
    print("clean",len(s),"quarantine",len(excluded),"at start",long_term.sum(),flush=True)
    print(summary[summary.group=="initial"][["rule","cagr_med","beat","draw_med","invest","pooled_annual"]].round(4).to_string(index=False))
    return a


if __name__=="__main__":
    continuous(Study())
