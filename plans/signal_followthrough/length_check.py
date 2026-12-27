"""Distinguish stock selection from time in market. Second counterfactual is deliberately retrospective."""
from frozen import np,pd,Tape,OUT,load_batch,save,profit
from simulate import summarize
from follow import More as Engine
from catalogue import Plan
from fixed_comparison import periods
from decompose import substitute
from evidence import aggregate,chain_ci


def strategy(b,engine,ref,first,limit):
    guard=engine.go(Plan("late",1,"control","",cap=limit,guard="return_to",start=first))
    ok=b["q"][:,first-1]
    lose=ok&(profit(1,b["c"][:,first-1])<=0)
    can=ok&~b.opp[:,1:first].any(1)
    return substitute(lose,guard,ref),can,lose&can


def shuffle(b,e,actual,use):
    """Expected return of assigning random peers' observed execution times within opening dates.

    To keep time effects separate, peer times replace both the time rule and the
    original reversal. A requested fill still obeys the receiving stock's limits.
    Every original trading slot is eligible once as a donor and once as a recipient.
    """
    t=b["t"]
    cash=actual["net"]
    out=cash.copy()
    duration=actual["days"].astype(float)
    days=duration.copy()
    rates=(cash>1.e-12).astype(float)
    prob=rates.copy()
    risk=(cash<=-.2).astype(float)
    losses=risk.copy()
    count=np.bincount(t,weights=use)
    keys=actual["day"].astype(int)*5+actual["sale"]
    elig=np.flatnonzero(use)
    total=np.zeros(b.n);active=np.zeros(b.n);lift=np.zeros(b.n)
    danger=np.zeros(b.n)
    for code in np.unique(keys[elig]):
        j=elig[keys[elig]==code]
        when,order=divmod(int(code),5)
        assert order in (0,1,2)
        share=np.bincount(t[j],minlength=len(count))/np.maximum(count,1.)
        v=share[t[elig]]
        if order==0:
            price=b["close"][elig,-1]
            cost=np.full(len(elig),60.)
        else:
            fill=np.full(len(elig),when)
            close=(order==2)&e.cl_ok[elig,when]
            fill[~close]=e.next[elig[~close],when+int(order==2)]
            mark=fill>60
            fill[mark]=60
            price=np.where(close,b["c"][elig,when],b["o"][elig,fill])
            price[mark]=b["close"][elig[mark],-1]
            cost=fill-(~close&~mark).astype(int)
        pnl=profit(1,price)
        assert np.isfinite(pnl).all()
        total[elig]+=v*pnl
        active[elig]+=v*cost
        lift[elig]+=v*(pnl>1.e-12)
        danger[elig]+=v*(pnl<=-.2)
        qq=keys[elig]==code
        np.testing.assert_allclose(pnl[qq],cash[elig[qq]],atol=1.e-11,rtol=0)
    out[elig]=total[elig];days[elig]=active[elig];prob[elig]=lift[elig];losses[elig]=danger[elig]
    return out,days,prob,losses


def main():
    tape=Tape();b=load_batch(1);e=Engine(b);spans=periods(b,tape)
    policies={}
    for n in range(15,61):
        policies[n]=e.go(Plan("until",1,"control","",cap=n))
    rows=[];attrib=[];fixed=[];examples=[]
    for span,mask in spans.items():
        for n in policies:
            rec=summarize(b,policies[n],policies[20],mask)
            fixed.append(dict(period=span,h=n,**rec))
    lengths=pd.DataFrame(fixed)
    save(lengths,"time_curve")
    for n in [15,20,25,30,35,40]:
        for m in [n+10,n+20,n+30,n+40]:
            if m>60:continue
            x,eligible,chosen=strategy(b,e,policies[n],n,m)
            for name,k in spans.items():
                stats=summarize(b,x,policies[n],k)
                same=lengths[lengths.period==name].iloc[np.abs(lengths.loc[lengths.period==name,"days"].to_numpy()-stats["days"]).argmin()]
                rows.append(dict(period=name,first=n,limit=m,equal=int(same.h),equal_days=same.days,equal_net=same.ret,
                    equal_win=same.win,equal_loss=same.loss20,excess=stats["ret"]-same.ret,
                    vs20=stats["ret"]-policies[20]["net"][k].mean(),**stats))
            if (n,m) not in [(20,40),(20,60),(30,50),(30,60)]:continue
            for label,mask in [("cohort",eligible),("delayed",chosen)]:
                net,days,win,tail=shuffle(b,e,x,mask)
                for period,test in spans.items():
                    lo,hi=tape.periods[period] if period!="test" else (tape.periods["middle"][0],tape.periods["full"][1])
                    gain=x["net"][test]-net[test]
                    mat=aggregate(b["t"][test],[gain],lo,hi-60)
                    ci,_=chain_ci(mat,120)
                    attrib.append(dict(period=period,first=n,limit=m,scope=label,n=int(test.sum()),
                       switched=int((mask&test).sum()),ret=x["net"][test].mean(),control=net[test].mean(),
                       win=(x["net"][test]>1e-12).mean(),control_win=win[test].mean(),loss=(x["net"][test]<=-.2).mean(),
                       control_loss=tail[test].mean(),days=x["days"][test].mean(),matched_days=days[test].mean(),
                       delta=gain.mean(),lo=ci[0,0],hi=ci[1,0]))
    save(pd.DataFrame(rows),"length")
    a=pd.DataFrame(attrib)
    save(a,"permutation")
    print(a.query("period=='full'")["first limit scope ret control delta lo hi win control_win days matched_days".split()].round(5).to_string(index=False))


if __name__=="__main__":main()
