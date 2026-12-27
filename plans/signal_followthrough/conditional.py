"""Do observations after entry help anticipate further adverse moves?

Excluded from each prediction task: alerts already past its loss threshold,
previous reversals and unobserved decision closes. No credit for predicting a past hit.
"""
from frozen import OUT, np,pd,Tape,load_batch,MODES,save,profit
from simulate import Engine,summarize
from risk_score import inputs,score,fit,auc
from catalogue import Plan


def past(b,age):
    q=b["q"][:,age]
    c=b["c"][:,age]
    trail=b["close"][:,1:age+1]
    lo=trail.min(1)
    hi=trail.max(1)
    w=max(1,age-4)
    turnover=b["vol"][:,age]
    m=b.mc.market.to_numpy()[b.x[:,1:age+1]]
    return np.column_stack([inputs(b),c-1.,lo-1.,hi-1.,c/hi-1.,c/trail[:,w-1]-1.,
         np.log1p(np.maximum(turnover,0)),b["atr"][:,age],b["d"][:,age],
         b["move"][:,age],b.factor(0)[:,age],b.env("breadth",age),b.env("hot",age),
         b.env("panic",age),b.env("m5",age),np.prod(1+m,axis=1)-1.])


def main():
    tape=Tape()
    b=load_batch(-1);t=b["t"]
    eng=Engine(b);base=eng.go("S60")
    testspan=t>=tape.periods["middle"][0]
    reports=[];records={}
    hazard={}
    for age in [1,3,5,10,20]:
        x=past(b,age)
        score0=b["c"][:,age]-1
        risk=~b.opp[:,1:age+1].any(axis=1)&b["q"][:,age]
        # Generate a hypothetical instruction for all names. Apply it only where
        # a fold's training threshold is crossed on the decision day.
        alt={k:v.copy() for k,v in base.items()}
        next_day=eng.next[eng.i,age+1]
        ok=next_day<=60
        ix=eng.i[ok]
        price=b["o"][ix,next_day[ok]]
        ret=profit(-1,price)
        k=next_day[ok]-1
        alt["net"][ok]=ret
        alt["days"][ok]=k
        alt["mae"][ok]=np.minimum(ret,eng.low[ix,k])
        alt["dd"][ok]=np.maximum(eng.dd[ix,k],1.-(1+ret)/eng.high[ix,k])
        alt["ratio"][ok]=price
        alt["adverse"][ok]=np.minimum(ret,eng.intra[ix,k])
        alt["day"][ok]=next_day[ok]
        alt["sale"][ok]=1
        alt["reason"][ok]=2
        alt["due"][ok]=age+1
        alt["blocked"][ok]=k>age
        alt["marked"][ok]=False
        # When no next opening is available, a locked buyback is marked on day 60.
        for col in alt:alt[col][~ok]=base[col][~ok]
        for lim in [.2,1.]:
            at_risk=risk&(eng.low[:,age]>-lim)
            target=base["mae"]<=-lim
            for tag in ("logit","price"):
                pred=np.full(b.n,np.nan)
                prior=np.full(b.n,np.nan)
                veto=np.zeros(b.n,bool)
                for year in range(2019,2027):
                    begin=int(tape.days.searchsorted(f"{year}-01-01"))
                    end=int(tape.days.searchsorted(f"{year+1}-01-01"))
                    train=(t>=tape.periods["full"][0])&(t+60<begin)&at_risk
                    test=at_risk&(t>=begin)&(t<end)
                    if not test.any():continue
                    prior[test]=target[train].mean()
                    if tag=="logit":
                        cfg=fit(x[train],target[train].astype(float))
                        pred[test],bands=score(x[test],cfg)
                        veto[test]=bands==5
                    else:
                        pred[test]=score0[test]
                        veto[test]=score0[test]>=np.quantile(score0[train],.8)
                selected=at_risk&testspan
                assert np.array_equal(np.isfinite(pred),selected)
                outcome={k:np.where(veto,alt[k],base[k]) for k in base}
                name=f"{tag}_{int(lim*100)}_{age}"
                hazard[name]=veto
                stats=summarize(b,outcome,base,testspan)
                reports.append(dict(model=tag,age=age,threshold=int(lim*100),at_risk=int(selected.sum()),
                   auc=auc(target[selected],pred[selected]),target_rate=target[selected].mean(),called=int(veto.sum()),
                   target_if_flagged=target[veto].mean(),target_if_not=target[selected&~veto].mean(),
                   already=int(target[testspan&~at_risk].sum()),
                   conditional_hits=int(target[veto].sum()),**stats))
    results=pd.DataFrame(reports)
    save(results,"conditional")
    np.savez(OUT/"conditional_flags.npz",**hazard)
    print(results.query("threshold==100")[
        "model age at_risk auc called target_if_flagged target_if_not ret delta hard ref_hard".split()].round(5).to_string(index=False))


if __name__=="__main__":main()
