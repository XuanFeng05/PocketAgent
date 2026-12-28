"""Exploratory second pass on early episodes only. See REFINEMENT.md."""
from repeat_windows import *
from landmarks import Frame
from direction import forward,isolated


def mean_effect(q,barrier,z,side,n,hi):
    prices,_=forward(q,barrier,z,side,n,hi)
    return dict(valid=len(prices),effect=prices.net.mean(),win=(prices.net>1.e-12).mean(),
                equal_date=prices.groupby("t").net.mean().mean())


def train(q,e,f,barrier):
    side=e.side
    keep=(e.start%q.T>=f.left)&(e.start%q.T+LENGTH<=f.right)
    ids=e.ids[keep];base=e.legacy[keep]
    hits=f.match(ids)>=0
    got=(base&hits).any(axis=1)
    n=20 if side==1 else 60
    worth=mean_effect(q,barrier,ids[base],side,n,f.hi)
    rows=[]
    for plan in plans():
        raw=e.emit(**plan)[keep]
        added=raw&~base
        total=added.sum()
        new_hit=np.sum((added&hits).any(axis=1)&~got)
        perf=mean_effect(q,barrier,ids[added],side,n,f.hi)
        ok=(500<=total<=.6*base.sum() and
             perf["effect"]>=.6*worth["effect"] and perf["effect"]>0 and perf["equal_date"]>0
             and new_hit>=.05*total)
        rows.append(dict(side=side,**plan,**perf,eligible=ok,added=total,new_hit=new_hit,
            add_rate=new_hit/max(1,total),base_effect=worth["effect"],base_n=int(base.sum()),
            base_hits=int(got.sum()),windows=len(got),rate=(got.sum()+new_hit)/len(got)))
    tries=pd.DataFrame(rows).sort_values(["new_hit","added","rule","gap","step"],ascending=[False,True,True,True,True])
    save(tries,SIDES[side]+"_rearm")
    ok=tries[tries.eligible]
    print(side,worth,"qualified",len(ok),flush=True)
    print((ok if len(ok) else tries).head(3).round(5).to_string(index=False),flush=True)
    return dict(plan=ok[["rule","gap","step"]].to_dict("records")[0] if len(ok) else None,
                qualified=len(ok),horizon=n,**worth)


if __name__=="__main__":
    q=Study();barrier=isolated(q)
    lock={SIDES[side]:train(q,Episodes(q,side,"early"),Frame(q,"early",side),barrier) for side in [1,-1]}
    doc("repeat_lock",lock)
    build_signals(q,lock)
