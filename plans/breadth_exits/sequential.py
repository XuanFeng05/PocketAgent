"""Rolling, retrospective test of picking an exit rule using only matured windows.

The first menu of 134 rules is used. Later explorations are never training candidates.
"""
from tape import np,pd,OUT,H,drawdown
from rules import RULES
from linked import curve_details

STRATEGIES=["best_return","window15","half_dd","robust"]
SCHEDULES=["expanding","last12"]


def decide(path,which):
    """Input is rule x historical events x days. No score uses any new entry's path."""
    returns=path[:,:,-1]
    risk=drawdown(path+1.,axis=2)
    means=returns.mean(1)
    if which=="best_return":
        score=means
    elif which=="window15":
        allowed=risk.max(1)<=.15
        if not allowed.any():return int(risk.max(1).argmin()),False
        score=np.where(allowed,means,-np.inf)
    elif which=="half_dd":
        score=means-.5*risk.mean(1)
    elif which=="robust":
        score=(returns.sum(1)-returns.max(1))/(returns.shape[1]-1)
    else:raise KeyError(which)
    return int(score.argmax()),True


def run():
    src=np.load(OUT/"daypaths.npz")
    keys=[r.key for r in RULES]
    indices=[list(src["keys"]).index(k) for k in keys]
    cal=pd.read_csv(OUT/"events.csv")
    times=np.load(OUT/"tape.npz")["dates"]
    rows=[]
    for mode,values in [("low_first","paths"),("high_first","high")]:
        arr=src[values][indices]
        for o in cal[cal.is_full].itertuples():
            finished=cal[(cal.t+H<=o.t)&(cal.mark<=o.date)].event.to_numpy()
            assert len(finished)>=12 and (finished<o.event).all()
            for schedule in SCHEDULES:
                prior=finished if schedule=="expanding" else finished[-12:]
                x=arr[:,prior,:]
                for model in STRATEGIES:
                    k,ok=decide(x,model)
                    z=arr[k,o.event]
                    rows.append(dict(event=o.event,date=o.date,order=mode,schedule=schedule,history=len(prior),
                        last_seen=cal.mark.iat[prior[-1]],objective=model,policy=keys[k],available=ok,
                        train=x[k,:,-1].mean(),train_max=drawdown(1+x[k],axis=1).max(),
                        ret=z[-1],dd=drawdown(z+1),delta=z[-1]-arr[0,o.event,-1]))
    d=pd.DataFrame(rows)
    d.to_csv(OUT/"walk_forward_choices.csv",index=False)
    summary=[]
    for (order,schedule,objective),group in d.groupby(["order","schedule","objective"]):
        arr=src["paths" if order=="low_first" else "high"]
        seq=group.sort_values("event")
        path=np.stack([arr[list(src["keys"]).index(r.policy),r.event] for r in seq.itertuples()])
        z,_=curve_details(path.T,times[seq.event],seq.date.iloc[0])
        top=group.policy.value_counts()
        summary.append(dict(order=order,schedule=schedule,objective=objective,n=len(group),rules=len(top),
            most=top.index[0],times=top.iloc[0],fallback=(~group.available).sum(),
            ret=group.ret.mean(),delta=group.delta.mean(),dd=group.dd.mean(),maxdd=group.dd.max(),
            risk15=(group.dd>.15).sum(),wins=(group.ret>0).sum(),linked=z["drawdown"]))
    f=pd.DataFrame(summary)
    f.to_csv(OUT/"walk_forward.csv",index=False)
    print(f[f.order=="low_first"][["schedule","objective","most","times","ret","dd","maxdd","linked","fallback"]].round(4).to_string(index=False))


if __name__=="__main__":run()
