"""Reorder the previous tradable-opportunity list, keeping the same dates and capacities."""
from skill_model import *
from factor_replay import features

OLD_FILTER={1:"menu_buy_broad",-1:"jump1"}


def lookup(q,t,s):
    lo,offset,stock,ready=bounds(q)
    rows=pd.DataFrame(dict(t=np.asarray(t),s=np.asarray(s)))
    index=np.full(len(rows),-1,"i4")
    for d,u in rows.groupby("t"):
        start,stop=offset[d-lo:d-lo+2]
        level=stock[start:stop]
        idx=np.searchsorted(level,u.s.to_numpy())+start
        if not np.array_equal(stock[idx],u.s.to_numpy()):raise AssertionError(d)
        index[u.index]=idx
    return index


def weights(t,x,k):
    # Ties at the cutoff split the remaining seats in expectation.
    col=pd.Series(np.where(np.isfinite(x),x,-np.inf))
    group=col.groupby(t)
    ahead=group.rank(ascending=False,method="min").to_numpy()-1
    size=group.rank(ascending=False,method="max").to_numpy()-ahead
    return np.minimum(1.,np.maximum(0.,k-ahead)/size)


def estimate(t,y,n,chosen,ref,h,fills):
    a=np.bincount(t,weights=chosen*y,minlength=n)
    b=np.bincount(t,weights=ref*y,minlength=n)
    quota=np.bincount(t,weights=ref,minlength=n)
    np.testing.assert_allclose(quota,np.bincount(t,weights=chosen,minlength=n),atol=1e-8)
    z=a-b;seats=quota.sum();net=a.sum()/seats
    dev=z.sum()/seats;value=dev+n*(z-quota*dev)/seats
    e=hac(value,h*2)
    crowded=np.bincount(t,minlength=n)>quota+1e-8
    common=np.flatnonzero(quota>0)
    result=dict(seats=round(seats),dates=int(len(common)),pool=len(t),crowded=int(crowded.sum()),
      ret=net,ref=b.sum()/seats,positive=(chosen*(y>1.e-12)).sum()/seats,
      ref_positive=(ref*(y>1.e-12)).sum()/seats,loss10=(chosen*(y<=-.1)).sum()/seats,
      ref_loss10=(ref*(y<=-.1)).sum()/seats,fill=(chosen*fills).sum()/seats,
      by_date=np.nanmean(safe(z,quota)),**e)
    return result,pd.DataFrame(dict(t=common,basic=b[common]/quota[common],selected_net=a[common]/quota[common],
                              diff=z[common]/quota[common],slots=quota[common]))


def run(q,x):
    labels,v=features();scores=load("scores");p=panel();rows=[];records=[];traces=[]
    for side in SIDES:
        d,missing=pool(q,x,"test",side)
        d=d.sort_values(["signal","s"]).reset_index(drop=True)
        block=lookup(q,d.signal,d.s)
        candidates={name:side*scores["value"][block,j] for j,name in enumerate(MODELS)}
        legacy=v[labels.key.to_list().index(OLD_FILTER[side]),d.id.to_numpy()]
        candidates["legacy"]=(legacy==1).astype(float)
        for span in PERIODS:
            lo,hi=q.span(span)
            for mode in (["original","fixed20"] if span=="test" else ["original"]):
                inside=(d.signal>=lo)&(d.signal<hi-(20 if mode=="fixed20" else 0))
                # Subperiods split by entry date without restarting the actual baseline portfolio.
                t=d.signal.to_numpy()[inside];s=d.s.to_numpy()[inside]
                live=d["fill"].to_numpy()[inside]
                pay=d.net.to_numpy()[inside].copy()
                if mode=="fixed20":
                    priceable=(p["barrier"][t+20,s]==p["barrier"][t,s])
                    live&=priceable
                    pay[:]=0.
                    pay[live]=profit(side,p["close"][t[live]+20,s[live]]/p["open"][t[live]+1,s[live]])
                for name,score in candidates.items():
                    z=score[inside]
                    for k in ([1,5,10] if mode=="original" else [5]):
                        chosen=weights(t,z,k)
                        random=weights(t,np.zeros(len(t)),k)
                        prev=weights(t,candidates["legacy"][inside],k)
                        h=20 if mode=="fixed20" or side==1 else 60
                        stats,days=estimate(t-lo,pay,hi-lo,chosen,random,h,live)
                        comp,_=estimate(t-lo,pay,hi-lo,chosen,prev,h,live)
                        meta=dict(side=side,model=name,period=span,mode=mode,k=k)
                        rows.append(dict(**meta,known=int(np.isfinite(z).sum()),vs_old=comp["diff"],old=comp["ref"],
                              old_lo=comp["lo"],old_hi=comp["hi"],**stats))
                        if span=="test" and mode=="original" and k==5:
                            days["t"]+=lo
                            days["date"]=q.days[days.t.to_numpy()]
                            records.append(days.assign(**meta))
                            if name in ("C","legacy"):
                                traces.append(pd.DataFrame(dict(**meta,id=d.id[inside].to_numpy(),s=s,t=t,score=z,
                                    selected=chosen,random=random,filled=live,net=pay)))
    ans=pd.DataFrame(rows)
    save(ans,"priority")
    save(pd.concat(records,ignore_index=True),"priority_dates")
    pd.concat(traces,ignore_index=True).to_parquet(OUT/"priority_rows.parquet",index=False)
    old=pd.read_csv(INC/"ranks_by_day.csv",encoding="utf-8-sig")
    view=ans.query("period=='test' and k==5 and mode=='original'")
    for s in SIDES:
        ref=old[(old.period=="test")&(old.k==5)&(old.side==s)&(old.key==OLD_FILTER[s])].iloc[0]
        r=view[(view.side==s)&(view.model=="legacy")].iloc[0]
        np.testing.assert_allclose([ref.base,ref.net,ref.seats],[r.ref,r.ret,r.seats],atol=1e-11)
    print(view[["side","model","pool","known","seats","crowded","ret","ref","diff","lo","hi","vs_old","positive"]].round(5).to_string(index=False))


if __name__=="__main__":run(*inputs())
