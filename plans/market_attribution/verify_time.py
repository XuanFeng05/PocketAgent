"""Re-price quoted opportunities and replay account balances one exchange session at a time."""
from timing_data import *
from market_gates import definitions
from cash_clock import drawdown


def day_nav(q,x,period,gate,slots=5,bound=5,gap=1,fee=.001):
    lo,hi=q.span(period);events_by_day={}
    for idx in np.flatnonzero((x.t>=lo)&(x.t<hi-1)&(x.d==1)):
        events_by_day.setdefault(x.t[idx],[]).append(idx)
    ref=load_legs(period);legs={r.id:r for r in ref[ref.side==1].itertuples()}
    cash=np.full(slots,1./slots)
    released=np.full(slots,lo-1)
    assets={};pending=None;last=-1000;nav=[];opened=[]
    for t in range(lo,hi):
        if pending is not None:
            k,orders,unit=pending
            for i in orders:
                if i not in legs:
                    assert not (q.bars["flag"][x.s[i],t]&BUY)
                    continue
                r=legs[i]
                assert r.entry==t and r.s not in assets and r.status!="isolated"
                assets[r.s]=[k,r,unit/q.bars["op"][r.s,t]/(1+fee),q.bars["op"][r.s,t]]
                cash[k]-=unit
            if any(v[0]==k for v in assets.values()):
                opened.append(t-1);last=t-1
            pending=None
        to_close=[]
        float_value=0.
        for s,(k,r,qty,old) in assets.items():
            quote=q.bars[s,t]
            if r.status=="closed" and t==r.stop:
                raw=quote["op"] if r.style=="open" else quote["cl"]
                amount=qty*raw*(1-fee)
                cash[k]+=amount
                to_close.append(s)
            else:
                if quote["flag"]&VALID:assets[s][3]=quote["cl"]
                float_value+=qty*assets[s][3]*(1-fee)
        for s in to_close:
            k=assets.pop(s)[0]
            released[k]=t
        assert cash.min()>=-1.e-9
        nav.append(float(cash.sum()+float_value))
        if t not in events_by_day or not gate[t] or (t-last)<gap:continue
        active={v[0] for v in assets.values()}
        free=[j for j in range(slots) if j not in active]
        if not free:continue
        k=min(free,key=lambda j:(released[j],j))
        signals=[i for i in events_by_day[t] if x.s[i] not in assets]
        if signals:pending=(k,signals,cash[k]/max(bound,len(signals)))
    return np.array(nav),np.array(opened)


def check_balances(q,x):
    gates=definitions(read("market_daily"))
    v=pd.read_parquet(OUT/"pace_paths.parquet").query("method in ['none','gap4']")
    ledger=read("pace_batches")
    count=0;worst=0.;years=0
    for (p,key,cap,method),d in v.groupby(["period","key","bound","method"]):
        y,t=day_nav(q,x,p,gates[key],5,int(cap),1 if method=="none" else 4)
        error=np.max(abs(d.sort_values("t").nav.to_numpy()-y))
        assert error<1e-10,(p,key,cap,method,error)
        same=ledger[(ledger.period==p)&(ledger.key==key)&(ledger["bound"]==cap)&(ledger.method==method)]
        np.testing.assert_array_equal(same.t,t)
        count+=1;worst=max(worst,float(error));years+=len(y)
    calendar=read("capital")
    for rule in ["dual","streak","dual_up","drop"]:
        y,dates=day_nav(q,x,"test",gates[rule],5,1,fee=.003)
        d=calendar[(calendar.period=="test")&(calendar.key==rule)&(calendar.slots==5)&(calendar.cost==.003)].iloc[0]
        np.testing.assert_allclose([d.end,d.mdd],[y[-1],drawdown(y)[0]],atol=1.e-11)
        assert len(dates)==d.batches
    return dict(account_cases=count,account_sessions=years,nav_max_error=worst,stress_cases=4)


def audit_quotes(q,x,P):
    data=pd.read_parquet(OUT/"attributed.parquet")
    obs=data.query("period=='test' and side==1")
    entries=obs.entry.to_numpy()
    assert np.all(entries==obs.signal+1)
    r=q.bars["op"][obs.s,entries]
    val=np.where(obs.clock==1,q.bars["op"][obs.s,obs.mark],q.bars["cl"][obs.s,obs.mark])
    np.testing.assert_allclose(val/r*.999/1.001-1.,obs.net,atol=1e-12)
    np.testing.assert_allclose(data.normal+data.timing+data.selection,data.net,rtol=0,atol=1e-12)
    rng=np.random.default_rng(652315)
    st=obs.drop_duplicates(["entry","mark","clock"])
    count=0;knn=0
    for w in st.itertuples():
        e=w.entry;t=w.signal;end=w.mark
        take=np.flatnonzero(((q.f["mask"][:,t]&ELIG)>0)&((q.bars["flag"][:,e]&BUY)!=0))
        exclude=((q.bars["flag"][take,e:end+1]&BLOCK)!=0).any(axis=1)
        s=take[~exclude]
        exit_px=q.bars["op" if w.clock==1 else "cl"][s,end].astype(float)
        bad=np.flatnonzero((q.bars["flag"][s,end]&VALID)==0)
        for pos in bad:
            ts=np.flatnonzero(q.bars["flag"][s[pos],e:end+1]&VALID)
            exit_px[pos]=q.bars["cl"][s[pos],e+ts[-1]]
        gross=exit_px/q.bars["op"][s,e]
        net=gross*.999/1.001-1.
        np.testing.assert_allclose(net.mean(),w.market,rtol=0,atol=1.e-12)
        assert len(s)==w.names
        if count%4==0:
            unpicked=~np.isin(s,x.s[(x.t==t)&(x.d==1)])
            compare=(q.stocks.board.to_numpy()[s]==q.stocks.board.iat[w.s])&unpicked
            factors=[]
            for k in ["liq","atr","bias","r5","r20"]:
                values=pd.Series(P[k][t,take].astype(float),index=take)
                ranked=(values.rank(method="average")-.5)/values.count()
                score=(ranked.loc[s].to_numpy()-ranked.loc[w.s])**2
                factors.append(score)
            dist=np.sum(factors,axis=0)
            possible=np.flatnonzero(compare&np.isfinite(dist))
            if len(possible)>=15:
                ordering=possible[np.argsort(dist[possible])]
                if len(ordering)==15 or dist[ordering[15]]-dist[ordering[14]]>1e-14:
                    np.testing.assert_allclose(np.mean(net[ordering[:15]]),w.near,atol=1e-11,rtol=0)
                    knn+=1
        count+=1
    return dict(long_marks=len(obs),market_clocks=count,independent_matches=knn,total_identity=len(data))


def main():
    q,x=inputs()
    result=audit_quotes(q,x,panel());print(result,flush=True)
    result.update(check_balances(q,x));print(result,flush=True)
    d=read("family28")
    assert len(d)==28
    np.testing.assert_allclose(d.holm,holm(d.p.fillna(1).to_numpy()),atol=1.e-12)
    r=read("capital")
    assert ((r.end>0)&(r.mdd>=0)&(r.mdd<1)).all()
    track=read("funded_attribution")
    np.testing.assert_allclose(track.stock,track.market+track["select"],atol=1.e-12)
    for h in (5,10,20,60):
        test=read("fixed").query("period=='test' and scope=='entries' and horizon==@h and side==1 and weight=='trade'").iloc[0]
        controls=read("clock_shifts").query("period=='test' and scope=='entries' and horizon==@h and weight=='trade' and key=='always'").iloc[0]
        np.testing.assert_allclose(test.timing,controls.lift,atol=1.e-11)
    doc("verified",result)


if __name__=="__main__":main()
