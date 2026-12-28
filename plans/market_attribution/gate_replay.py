"""Apply each observed market state only to initiating longs. Preserve all original exit clocks."""
from market_gates import *
from factor_replay import admit
from efi_stats import safe
from trade_clock import compute
from realtime import STRESS


def candles_taken(q,legs,states,long_only=False):
    side=legs.side.to_numpy();t=legs.signal.to_numpy()
    active=np.column_stack([value[t] for value in states.values()])
    active[side<0]=not long_only
    return engine(legs,active,q),active


def summarize(q,x,legs,m,rules,p,case,save_rows=False):
    flags,tickets=candles_taken(q,legs,rules,case=="only_long")
    assert list(rules)[0]=="always"
    valid=(legs.side.to_numpy()==1)&legs.net.notna().to_numpy()
    baseline=flags[:,0]&valid
    frame=legs[baseline]
    stats=path_stats(frame.net.to_numpy(),frame.signal.to_numpy(),frame.s.to_numpy(),frame.worst.to_numpy(),
               frame.days.to_numpy(),frame.ratio.to_numpy(),1,frame.status.to_numpy()=="closed",q.T)
    rows=[];examples=[];closing=[];evidence=[]
    lo,hi=q.span(p)
    tick=legs.signal.to_numpy();stock=legs.s.to_numpy()
    for j,(k,condition) in enumerate(rules.items()):
        a=SimpleNamespace(side=1,key=k,keep=1,id=j)
        r=evaluate(q,p,legs,flags,tickets,a,j,stats)
        trades=flags[:,j]&valid
        book=legs[trades]
        all_days=np.zeros(q.T+1,dtype="i4")
        np.add.at(all_days,book.entry.to_numpy(),1)
        ends=book.mark.to_numpy()+(book["style"].to_numpy()!="open")
        np.add.at(all_days,ends,-1)
        held=all_days.cumsum()[lo:hi]
        price=book.groupby("signal").net.mean()
        timing=condition[lo:hi]
        record=dict(case=case,allowed_days=int(timing.sum()),active_days=int((held>0).sum()),
            exposure=(held>0).mean(),flat=(held==0).mean(),price_win=(price>0).mean() if len(price) else np.nan,
            lost_net=legs.net[baseline&~trades].mean(),new_return=legs.net[trades&~baseline].mean(),**r)
        rows.append(record)
        if p=="test" and case=="switch":
            by_day=legs[baseline|trades].copy()
            by_day["gate"]=k
            by_day["base"]=baseline[by_day.index]
            by_day["selected"]=trades[by_day.index]
            by_day["difference"]=by_day.net*(by_day.selected.astype(int)-by_day.base.astype(int))
            if k in ("always","weak80","dual","streak","dual_up","drop","up10"):
                evidence.append(by_day)
            for yr in np.unique(q.years[lo:hi]):
                part=by_day[q.years[by_day.signal.to_numpy()]==yr]
                raw=part.net[part.base];sel=part.net[part.selected]
                examples.append(dict(key=k,year=int(yr),base=len(raw),n=len(sel),raw=raw.mean(),
                    mean=sel.mean(),sum_net=sel.sum(),delta=sel.sum()-raw.sum(),
                    loss=(part.base&~part.selected&(part.net<0)).sum(),
                    profit=(part.base&~part.selected&(part.net>0)).sum(),extra=(part.selected&~part.base).sum()))
        if save_rows:
            part=book[["id","signal","s","entry","stop","mark","style","status","net","days"]].copy()
            part["tier"]=x.tier[book.id.to_numpy()];part["key"]=k;part["period"]=p
            closing.append(part)
    if evidence:
        audit=pd.concat(evidence,ignore_index=True)
        audit.to_parquet(OUT/"states_ledger.parquet",index=False)
    return rows,examples,closing


def main():
    q,x=inputs();m=read("market_daily");states=definitions(m)
    allrows=[];annual=[];cash=[]
    for p in DATES:
        legs=load_legs(p)
        for case in (["switch","only_long","strict"] if p=="test" else ["switch","only_long"]):
            if case=="strict":legs=compute(q,x,p,STRESS,False)
            r,v,c=summarize(q,x,legs,m,states,p,case,case=="only_long")
            allrows+=r;annual+=v;cash+=c
        print(p,len(allrows),flush=True)
    d=pd.DataFrame(allrows)
    save(d,"replay");save(pd.DataFrame(annual),"replay_years")
    pd.concat(cash,ignore_index=True).to_parquet(OUT/"cash_orders.parquet",index=False)
    prior=pd.read_csv(INC/"replays.csv",encoding="utf-8-sig").query("side==1 and key=='market_down' and keep==1")
    for a in prior.itertuples():
        r=d[(d.period==a.period)&(d["case"]=="switch")&(d.key=="weak80")].iloc[0]
        assert r.n==a.n
        np.testing.assert_allclose([r.net,r.win,r.contribution],[a.net,a.win,a.contribution],atol=1.e-12)
    print(d[(d.period=="test")&(d["case"]=="switch")][
         "key n dates win net date_net contribution flat skip_win skip_loss added".split()].round(4).to_string(index=False))


if __name__=="__main__":main()
