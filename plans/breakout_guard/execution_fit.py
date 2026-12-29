"""Secondary question. Can a clock chosen before the opening improve the fill by using the close?"""
from guard_accounts import *
from guard_features import get_features
from event_model import encode

FIELDS="""r1 r5 r20 r60 x5 x20 lead atrp clv highday lock openlock body upper lower spread
gap bias rsi z vol vol5 previous_volume liq priorlock firstlock streak up5 trend5 atr_jump retreat
break20 break60 margin20 margin60 age60 band20 band60 above hold_high tested quiet efficiency score""".split()


def inputs_for(b,f):
    return f.assign(score=b.tape.score)[FIELDS].to_numpy(dtype=float)


def fit(m,b,f):
    # The realized sale vs a sale at the first feasible close. Right-tail labels
    # that would require an unknown future opening are excluded from training.
    d=b.tape;s=d.s.to_numpy();t=d.signal.to_numpy()
    close,ok=closing_orders(m,b);adjusted=make(m,b,"auction",close,close=ok)
    mask=~d.initial.to_numpy()&(t+20<b.hi)&((close<d.back.to_numpy())|(d.back.to_numpy()<=t+20))
    raw=inputs_for(b,f)[mask]
    q=np.nanquantile(raw,np.arange(.01,1,.01),axis=0)
    x=encode(raw,q);target=np.clip(adjusted.delta[mask],-.15,.15)
    date=t[mask];num=np.bincount(date)
    y=target-np.bincount(date,weights=target)[date]/num[date]
    for j in range(x.shape[1]):
        x[:,j]-=np.bincount(date,weights=x[:,j])[date]/num[date]
    w=1/np.sqrt(num[date]);w=w/w.sum()
    coef=np.linalg.solve(x.T@(w[:,None]*x)+.035*np.eye(x.shape[1]),x.T@(w*y))
    levels=np.quantile(encode(raw,q)@coef,[.70,.80,.90])
    return q,coef,levels,mask.sum()


def run():
    m=Market();models={}
    pars=[]
    for prior in ("early","dev"):
        b=reference(m,prior);f=get_features(b)
        q,beta,levels,n=fit(m,b,f)
        models[prior]=(q,beta,levels)
        for j,key in enumerate(FIELDS):
            pars.append(dict(model=prior,n=n,feature=key,beta=beta[j+1],square=beta[j+1+len(FIELDS)]))
    save(pd.DataFrame(pars),"time_model/coefficients")
    rows=[];all_matches=[];details=[];checks=[];annual=[]
    for sample in ["dev","full","late",*range(2019,2027)]:
        b=reference(m,sample)
        if isinstance(sample,int):
            from guard_features import features
            f=features(m,b)
        else:f=get_features(b)
        d=b.tape;market=make(m,b,"base");base,_=replay(m,b,market)
        if sample=="full":
            match_original(base)
        close,ok=closing_orders(m,b)
        for model,(q,coef,level) in models.items():
            if model=="dev" and (sample in ("full","dev") or (isinstance(sample,int) and sample<2024)):continue
            est=encode(inputs_for(b,f),q)@coef
            for cutoff,v in zip((30,20,10),level):
                gate=est>v
                key=f"{model}_{cutoff}"
                plan=make(m,b,key,close,mask=gate,action="close",close=ok)
                frame,_=replay(m,b,plan)
                metric=stats(base[b.cohort],frame[b.cohort],"initial")
                if isinstance(sample,int):
                    annual.append(dict(year=sample,model=model,q=cutoff,**metric))
                    continue
                order=paired_stats(d,market,plan)
                sub=paired_stats(d,market,plan,mask=plan.chosen)
                detail=dict(period=sample,model=model,q=cutoff,sales=plan.chosen.sum(),
                     fallback=(plan.chosen&~ok).sum(),valid=order['n'],
                     mean=plan.delta[plan.chosen].mean(),kept=sub['protection'],sub10=sub['keep10'],
                     med=metric["annual"],base=metric["base_ann"],diff=metric["annual_gap"],dd=metric["dd"],
                     base_dd=metric["base_dd"],beat=metric["beat"],lose=metric["lose"],**order)
                rows.append(detail)
                for comp,v in gain_test(m,b,plan,f,boots=1000).items():
                    all_matches.append(dict(period=sample,model=model,q=cutoff,match=comp,**v))
                if cutoff==20:
                    for slip in (.001,.003,.005):
                        stress=make(m,b,key,close,mask=gate,action="close",close=ok,slip=slip)
                        current,_=replay(m,b,stress)
                        st=stats(base[b.cohort],current[b.cohort],"initial")
                        z=paired_stats(d,market,stress)
                        checks.append(dict(period=sample,model=model,slip=slip,median=st["annual"],gap=st["annual_gap"],
                              dd=st["dd"],rate=z["pain_reduction"],protected=z["protection"],keep10=z["keep10"]))
                    if sample=="full":
                        details.append(pd.DataFrame(dict(s=d.s,t=d.signal,pred=est,take=plan.chosen,
                                late=ok&plan.chosen,return_at=plan.back,exit_at=plan.out,delta=plan.delta,base=d.change)))
        print(sample,len(b.tape),flush=True)
    r=pd.DataFrame(rows);save(r,"time_model/scores")
    save(pd.DataFrame(annual),"time_model/years")
    save(pd.DataFrame(all_matches),"time_model/matched")
    save(pd.DataFrame(checks),"time_model/stress")
    pd.concat(details,ignore_index=True).to_parquet(OUT/"time_model/selection.parquet",index=False)
    print(r[["period","model","q","sales","mean","med","base","diff","dd","beat","lose","pain_reduction","protection","keep10"]].round(5).to_string(index=False))


if __name__=="__main__":
    with study_command(OUT/"time_model"):run()
