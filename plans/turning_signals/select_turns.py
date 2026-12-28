"""Rank candidate signals on historical pivot coverage before reading later results or P&L."""
from turns import *
from landmarks import Frame
from prompts import throttle

BUDGETS=("equal","focus","wide")
GAPS=(1,3,5,10)


def candidates(side):
    return np.load(OUT/(SIDES[side]+"_raw.npz"))


def sample(f,q,raw,gap,side):
    use=throttle(raw,q.T,gap)
    stats=f.score(use)
    times=use%q.T
    m=(times>=f.left)&(times<f.right)
    ids=use[m]
    stats.update(stocks=int(len(np.unique(ids//q.T))),dates=int((np.bincount(ids%q.T)>0).sum()),
                 executable=int(q.traded(ids,side).sum()))
    return stats


def choose(q,side,period="early"):
    start=time.monotonic()
    f=Frame(q,period,side)
    eligible=int(((q.f["mask"][:,f.left:f.right]&ELIG)>0).sum())
    full=(q.f["mask"].reshape(-1))
    info=read(SIDES[side]+"_options").set_index("key")
    menus={}
    with candidates(side) as a:
        for k in a.files:menus[k]=q.restrict(a[k],period,right=1)
    base=f.score(menus["original"])
    limits=dict(equal=base["n"],focus=int(.012*eligible),wide=int(.032*eligible))
    results=[]
    for k,v in menus.items():
        for gap in GAPS:
            scores=sample(f,q,v,gap,side)
            results.append(dict(side=side,key=k,gap=gap,title=info.title[k],kind=info.kind[k],**scores))
    panel=pd.DataFrame(results)
    panel["valid"]=(panel.dates>=100)&(panel.stocks>=500)
    panel["rate"]=250*panel.n/eligible
    save(panel,SIDES[side]+"_training")
    selected={}
    both=[]
    for name,n in limits.items():
        d=panel[panel.valid&(panel.n<=n)].sort_values(["hits","yield100","key","gap"],
            ascending=[False,False,True,True])
        if not len(d):raise ValueError((side,name,"no candidate in budget"))
        best=d.iloc[0]
        key=best.key;gap=int(best.gap)
        options=[dict(keys=[key],gap=gap,n=int(best.n),hits=int(best.hits),yield100=float(best.yield100))]
        for k,v in menus.items():
            if k==key:continue
            # No rejected union can fit if the subset already exceeds the quota,
            # except for boundary effects. Evaluate all to avoid this shortcut.
            raw=np.union1d(menus[key],v)
            z=throttle(raw,q.T,gap)
            scores=f.score(z)
            ok=bool(scores["n"]<=n and scores["yield100"]>=best.yield100*.9 and scores["hits"]>=best.hits*1.05)
            both.append(dict(stage=name,main=key,extra=k,gap=gap,qualified=ok,**scores))
            if ok:options.append(dict(keys=[key,k],gap=gap,n=int(scores["n"]),hits=int(scores["hits"]),
                                      yield100=float(scores["yield100"])))
        choice=sorted(options,key=lambda x:(-x["hits"],-x["yield100"],x["keys"]))[0]
        choice["budget"]=n;choice["eligible"]=eligible
        selected[name]=choice
    save(pd.DataFrame(both),SIDES[side]+"_unions")
    print(side,"baseline",base,"selected",selected,"seconds",round(time.monotonic()-start,2),flush=True)
    return selected


def expand(q,side,plan,period,first_only=False):
    lo,hi=q.span(period)
    with candidates(side) as a:
        raw=a[plan["keys"][0]]
        for k in plan["keys"][1:]:raw=np.union1d(raw,a[k])
    return throttle(q.restrict(raw,period),q.T,plan["gap"])


def chosen_sets(q,side,lock=None):
    options=(obj("locked") if lock is None else lock)[SIDES[side]]
    base=q.signal(side)
    data={"original":base}
    for label,plan in options.items():
        # Reset at the pre-2011 split. All modern subsets inherit the same live history.
        data[label]=np.sort(np.concatenate([expand(q,side,plan,p) for p in ("old","full")]))
    return data


def main():
    q=Study()
    chosen={SIDES[s]:choose(q,s) for s in (1,-1)}
    doc("locked",chosen)
    source={}
    for side in (1,-1):
        source.update({SIDES[side]+"_"+k:z for k,z in chosen_sets(q,side,chosen).items()})
    np.savez(OUT/"events.npz",**source)


if __name__=="__main__":main()
