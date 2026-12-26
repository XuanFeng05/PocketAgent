"""Can historically earned factor votes improve a frozen, deterministic entry screen?

Scores are trained only on windows with known marks. There is no hyperparameter fitting,
no stochastic trading rule, and no externally hosted model.
"""
from archive import np,pd,OUT,HORIZONS,bit
from engine import Study,dates,market,anchors,screen
from dense import best,picks,rank
from risk import horizon,drawdown
from session_limits import guard
import sys
from dataclasses import dataclass

ROBUST=2000
MIN_TRAIN=12
CONT=["discount","relative_ATR","low_RSI","quiet","strength_60_5","reversal_5",
      "reversal_20","small_amount","low_price","low_ATR","intraday_strength","daily_loss"]


def inputs(m,t,mask):
    a=m.bar[t]
    ids=np.flatnonzero(mask)
    v=a[mask]
    cont=[-v["d"],-v["z"],-v["rsi"],-v["vol"],(1+v["r60"])/(1+v["r5"])-1,-v["r5"],
          -v["r20"],-v["amt"],-v["px"],-v["atr"],(v["c"]-v["l"])/(v["h"]-v["l"]),-v["move"]]
    # Continuous rank scores range over roughly [-.5, .5].
    raw=np.column_stack(cont).astype(float)
    c=pd.DataFrame(raw).rank(pct=True,method="average").fillna(.5).to_numpy()
    d=np.unpackbits(v["flags"],axis=1,count=99,bitorder="little").astype(float)
    x=np.hstack([c,d])
    if len(ids):x-=x.mean(0,keepdims=True)
    return ids,x


@dataclass
class Example:
    t:int
    h:int
    ids:np.ndarray
    x:np.ndarray
    path:np.ndarray
    price:np.ndarray
    ok:np.ndarray
    market:float
    matched:np.ndarray
    shadow:np.ndarray
    def moment(self):
        # Event-equal moments, target 1 = rank in the cross-section; 2 = win; 3 = clipped return.
        y=self.path[:,-1]
        rank=pd.Series(y).rank(method="average",pct=True).to_numpy()
        targets=np.column_stack([rank,(y>0),np.clip(y,-.2,.2)])
        return self.x.T@self.x/len(y),self.x.T@(targets-targets.mean(0))/len(y)


def example(s,t,h):
    a=s.m.bar[t]
    ids,x=inputs(s.m,t,screen(a,"ordinary"))
    if not len(ids):return None
    curve,_,_=horizon(s.m,t,h)
    r=s.mark(t,h)
    return Example(t,h,ids,x,curve[:,ids].T,a["px"][ids],r.ok[ids],
                   curve[-1,a["valid"]>0].mean(),r.peer[ids],r.ret[ids])


def top(scores,k):
    return np.argsort(-scores,kind="stable",axis=0)[:k]


def features():
    labels=pd.read_csv(OUT.parent/"factor_entries_20261127/labels.csv")
    sets=labels.family.tolist()[:99]
    state=labels.state.tolist()[:99]
    return ["连续"]*len(CONT)+sets,CONT+state


def weights(g,b):
    p=len(g)
    # Fixed penalty for a linear rank score; all x are demeaned. No intercept.
    coef=np.linalg.solve(g+np.eye(p)*.10,b)
    raw=coef[:,0]
    flags=np.zeros(p)
    flags[12:]=np.linalg.solve(g[12:,12:]+np.eye(p-12)*.10,b[12:,0])
    only=np.zeros(p)
    only[:12]=np.linalg.solve(g[:12,:12]+np.eye(12)*.10,b[:12,0])
    # Reward useful directions without granting larger families more total votes.
    family,_=features()
    size=np.array([family.count(k) for k in family])
    vote=b[:,1]/(np.diagonal(g)+.05)/size
    votes=vote.copy();votes[:12]=0
    return dict(ridge_rank=raw,ridge_flags=flags,ridge_cont=only,
                ridge_win=coef[:,1],ridge_return=coef[:,2],reward=vote,reward_flags=votes)


def result(ex,indices):
    v=ex.path[indices]
    p=v[:,-1]
    path=v.mean(0)
    obs=ex.ok[indices]
    return dict(n=len(indices),observed=int(obs.sum()),cash=p.mean(),wins=(p>0).mean(),
        cash_edge=p.mean()-ex.market,gain=p.mean()-ex.path[:,-1].mean(),dd=drawdown(1+path),
        mae=min(0,path.min()),loss10=(p<-.1).mean(),
        mean_observed=ex.shadow[indices][obs].mean() if obs.any() else np.nan,
        peer=(ex.shadow[indices]-ex.matched[indices])[obs].mean() if obs.any() else np.nan)


def bootstrap(ex,grams,targets,k,anchor,fit,unitlabels):
    """How often does a score change its shortlist when past *years* are resampled?"""
    regs=np.unique(unitlabels)
    n=len(regs);d=ex.x.shape[1]
    rng=np.random.default_rng(2049+31*ex.h+ex.t)
    gram=np.array([grams[unitlabels==r].sum(0) for r in regs])
    rhs=np.array([targets[unitlabels==r,:,0].sum(0) for r in regs])
    count=np.array([(unitlabels==r).sum() for r in regs])
    outcomes=[];coef=[];agreement=[]
    actual=np.zeros(len(ex.ids));actual[fit]=1
    times=np.zeros(len(ex.ids))
    base=ex.path[anchor,-1].mean()
    for u in range(0,ROBUST,64):
        guard()
        left=min(ROBUST-u,64)
        sample=rng.multinomial(n,np.full(n,1/n),size=left).astype(float)
        mats=(sample@gram.reshape(n,-1)).reshape(-1,d,d)
        mats[:,np.arange(d),np.arange(d)]+=(.1*(sample@count))[:,None]
        solution=np.linalg.solve(mats,(sample@rhs)[:,:,None])[:,:,0]
        score=ex.x@solution.T
        names=np.argpartition(-score,k-1,axis=0)[:k]
        times+=np.bincount(names.ravel(),minlength=len(times))
        outcomes.extend(ex.path[names,-1].mean(0))
        agreement.extend(actual[names].mean(0))
        coef.extend(solution)
    y=np.array(outcomes)
    z=np.array(coef)
    return dict(boot_mean=y.mean(),low=np.quantile(y,.05),high=np.quantile(y,.95),
         beat_discount=(y>base).mean(),overlap=np.mean(agreement),mean_set=(times>=ROBUST*.5).sum(),
         mean_stable=(times>=ROBUST*.8).sum(),discount_coef_pos=(z[:,0]>0).mean(),
         strength_coef_pos=(z[:,4]>0).mean())


def prepare(s,h,gate):
    # Subperiods are separated by design. No training approval before a completed return.
    from overview import GATES
    ts=[t for p in ("old","full") for t in anchors(s.f,*dates(s.m,p),h,0,*GATES[gate])]
    for t in ts:
        guard()
        y=example(s,t,h)
        if y is not None:yield y


def run_one(s,h,gate,robust):
    history=[]
    events=[];weights_log=[];stab=[]
    families,states=features()
    for ex in prepare(s,h,gate):
        guard()
        t=ex.t
        allow=[(j,g,b) for j,g,b in history if j+h<=t]
        n=len(ex.ids)
        yr=s.m.dates[t].year
        if n>=20 and len(allow)>=MIN_TRAIN:
            ts,grams,targets=map(np.stack,zip(*allow))
            assert ts.max()+h<=t
            for version in ["expanding","last20","modern"]:
                take=ts>=s.m.cut if version=="modern" else np.ones(len(ts),dtype=bool)
                if version=="last20":take[:-20]=False
                if take.sum()<MIN_TRAIN:continue
                ws=weights(grams[take].mean(0),targets[take].mean(0))
                ss={key:ex.x@v for key,v in ws.items()}
                ss.update(discount=ex.x[:,0],norm=ex.x[:,1],strength=ex.x[:,4],
                          fall20=ex.x[:,6],rsi=ex.x[:,2],quiet=ex.x[:,3])
                for size,k in [("quintile",int(np.ceil(n*.2))),("twenty",min(n,20))]:
                    current={label:top(score,k) for label,score in ss.items()}
                    actual_vec=current["discount"]
                    ref=ex.path[actual_vec,-1].mean()
                    meta=dict(date=s.m.days[t],t=t,year=yr,h=h,gate=gate,history=version,train=int(take.sum()),
                          size=size,pool=n,train_last=s.m.days[ts[take].max()+h],period="old" if t<s.m.cut else "full")
                    for label,idx in current.items():
                        res=result(ex,idx)
                        events.append(dict(**meta,model=label,**res,
                            delta=res["cash"]-ref,overlap=np.isin(idx,actual_vec).mean()))
                    if version=="expanding" and size=="quintile" and t>=s.m.cut:
                        if robust:
                            st=bootstrap(ex,grams,targets,k,actual_vec,current["ridge_rank"],s.m.dates[ts].year.to_numpy())
                            stab.append(dict(**meta,**st))
                        for i,v in enumerate(ws["ridge_rank"]):
                            weights_log.append(dict(date=s.m.days[t],family=families[i],label=states[i],h=h,
                                gate=gate,id=i,coef=v,contribution=np.std(ex.x[:,i])*v))
        if n>=20:
            g,b=ex.moment()
            history.append((t,g,b))
    return events,weights_log,stab


def main():
    s=Study()
    parts=[];weights_log=[];stab=[]
    robust="--bootstrap" in sys.argv
    out=OUT/"weights"
    out.mkdir(exist_ok=True)
    for gate in ("dual","b20","atr","b30","rsi"):
        for h in (20,5,10,60):
            prefix=out/f"{gate}_{h}"
            if "--resume" in sys.argv and prefix.with_suffix(".parquet").exists():
                parts.append(pd.read_parquet(prefix.with_suffix(".parquet")))
                weights_log.append(pd.read_parquet(prefix.with_suffix(".weights")))
                if prefix.with_suffix(".boot").is_file():
                    stab.append(pd.read_parquet(prefix.with_suffix(".boot")))
                continue
            tick=time.monotonic()
            a,b,c=run_one(s,h,gate,robust and (gate=="dual" or h==20))
            a=pd.DataFrame(a);b=pd.DataFrame(b);c=pd.DataFrame(c)
            a.to_parquet(prefix.with_suffix(".parquet"),index=False)
            b.to_parquet(prefix.with_suffix(".weights"),index=False)
            if not c.empty:
                c.to_parquet(prefix.with_suffix(".boot"),index=False)
                stab.append(c)
            parts.append(a);weights_log.append(b)
            s.mark.cache_clear()
            print(gate,h,len(a),len(c),round(time.monotonic()-tick,1),flush=True)
    f=pd.concat(parts,ignore_index=True)
    f.to_parquet(OUT/"online_events.parquet",index=False)
    pd.concat(weights_log,ignore_index=True).to_parquet(OUT/"online_weights.parquet",index=False)
    if stab:pd.concat(stab,ignore_index=True).to_csv(OUT/"online_stability.csv",index=False)
    groups=f.groupby(["period","gate","h","history","size","model"])
    results=groups["cash wins cash_edge gain dd mae loss10 peer delta overlap".split()].mean()
    results["events"]=groups.size()
    results["beat_discount"]=groups.delta.apply(lambda x:(x>1e-8).mean())
    results["median_delta"]=groups.delta.median()
    results["omit_best_delta"]=(groups.delta.sum()-groups.delta.max())/(groups.size()-1)
    results["win_windows"]=groups.cash.apply(lambda x:(x>0).mean())
    results["worst"]=groups.cash.min()
    results.reset_index().to_csv(OUT/"online.csv",index=False)


if __name__=="__main__":
    import time
    main()
