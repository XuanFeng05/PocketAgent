"""Check if apparent selection benefit is largely market beta or a simple loser effect.

Nearest comparison lists chosen with information at signal close, never from future outcomes.
Cash marks use no backfill. Matched names form a diagnostic and may recur in multiple matches.
"""
from archive import np,pd,OUT,HORIZONS,bit
from engine import Study,dates,shock,tradable
from market import anchors
from dense import best,picks
from session_limits import guard
from functools import lru_cache
import sys

def rank(x,ok):
    return pd.Series(np.where(ok,x,np.nan)).rank(pct=True).fillna(.5).to_numpy()


def controls(s,t):
    m=s.m
    a=m.bar[t]
    valid=a["valid"]>0
    # Use the last 120 market days excluding the most recent 20, require 40 overlaps.
    # For early 1997 only, use a partial market history and flag the sparse cases.
    previous=max(0,t-120)
    end=max(t-20,previous)
    hist=m.bar[previous:end]
    good=hist["valid"]>0
    count=good.sum(0)
    x=s.f.ret.to_numpy()[previous:end,None]
    y=hist["move"].astype(float)
    n=np.maximum(count,1.)
    xm=(good*x).sum(0)/n
    ym=(good*y).sum(0)/n
    xv=(good*x*x).sum(0)/n-xm*xm
    vol=np.sqrt(np.maximum((good*y*y).sum(0)/n-ym*ym,0))
    beta=((good*x*y).sum(0)/n-xm*ym)/np.maximum(xv,1e-10)
    mask=valid&(count>=40)
    beta=np.where(mask,beta,np.nan)
    vol=np.where(mask,vol,np.nan)
    # Price, turnover proxy, pre-shock volatility/beta, pre-shock relative strength.
    trend=(1+a["r60"])/np.maximum(1+a["r20"],.01)-1
    dims=np.column_stack([rank(v,valid) for v in [a["px"],a["amt"],vol,beta,trend,a["r5"],a["r20"]]])
    return dims,beta


def nearest(x,seed,pool,board,k=20):
    """Match without using the selected shares themselves. Ticker-stable ties."""
    matches=[]
    for b in np.unique(board[seed]):
        candidates=np.flatnonzero(pool&~seed&(board==b))
        if not len(candidates):continue
        ids=np.flatnonzero(seed&(board==b))
        for j in range(0,len(ids),128):
            a=ids[j:j+128]
            block=x[candidates]
            # Direct squared Euclidean distance on percentile coordinates.
            dist=(x[a]**2).sum(1)[:,None]+(block**2).sum(1)[None,:]-2*x[a]@block.T
            take=min(k,len(candidates))
            choice=np.argpartition(dist,take-1,axis=1)[:,:take]
            matches.append((a,candidates[choice],np.sqrt(np.maximum(0,np.take_along_axis(dist,choice,axis=1))).mean(1)))
    return matches


def match_stats(match,ret):
    a=np.concatenate([ret[i] for i,_,_ in match])
    b=np.concatenate([ret[j].mean(1) for _,j,_ in match])
    dist=np.concatenate([d for _,_,d in match])
    win_ctl=np.concatenate([(ret[j]>0).mean(1) for _,j,_ in match])
    return dict(eligible=len(a),names=len(set(np.concatenate([j.reshape(-1) for _,j,_ in match]))),
                ret=a.mean(),ref=b.mean(),edge=(a-b).mean(),win=(a>0).mean(),
                refwin=win_ctl.mean(),gap=dist.mean())


def compare_day(s,t,h):
    m=s.m;a=m.bar[t]
    p=picks(m,t)
    z=p["discount_q"]
    if not z.any():return []
    r=s.mark(t,h)
    ret=r.carry
    x,beta=controls(s,t)
    matched=[]
    universe=p["tradable"]&~shock(a)
    for label,pool,dims in [
        ("style",universe,x[:,:5]),
        ("style_all",p["market"],x[:,:5]),
        ("style_and_loss",universe,x),
        ("style_within",p["normal"],x[:,:5]),
        ("style_and_loss_within",p["normal"],x)]:
        for k in ([5,20,50] if label in ("style","style_and_loss") else [20]):
            matches=nearest(dims,z,pool,m.board,k=k)
            if not matches:continue
            matched.append(dict(bench=label,neighbors=k,**match_stats(matches,ret)))
    n=int(z.sum())
    for name,measure in [
        ("fall5",-a["r5"]),("fall20",-a["r20"]),("fall60",-a["r60"]),
        ("rsi",-a["rsi"]),("atr",-a["z"]),("high_beta",np.nan_to_num(beta,nan=-10)),
        ("amount",-a["amt"]),("high_atr",a["atr"])]:
        for condition,u in [("all",universe),("in",p["normal"])]:
            group=best(measure,u,n)
            if not group.any():continue
            matched.append(dict(bench=f"{name}_{condition}",neighbors=0,eligible=n,names=int(group.sum()),
                                 ret=ret[z].mean(),ref=ret[group].mean(),edge=ret[z].mean()-ret[group].mean(),
                                 win=(ret[z]>0).mean(),refwin=(ret[group]>0).mean(),
                                 share=(group&z).sum()/n))
    for row in matched:
        row.update(t=t,h=h,date=m.days[t],observed=n)
    return matched


def main():
    s=Study()
    output=[]
    for period in ["full","old","recent"]:
        for h in HORIZONS:
            for t in anchors(s.f,*dates(s.m,period),h,0,"dual"):
                guard()
                batch=compare_day(s,t,h)
                for r in batch:r["period"]=period
                output.extend(batch)
            print("matched",period,h,len(output),flush=True)
    f=pd.DataFrame(output)
    f.to_csv(OUT/"style_events.csv",index=False)
    g=f.groupby(["period","h","bench","neighbors"])
    a=g.mean(numeric_only=True)
    a["events"]=g.size()
    a["positive"]=g.edge.apply(lambda v:(v>0).mean())
    a["median_edge"]=g.edge.median()
    a["worst_edge"]=g.edge.min()
    a["omit_best_edge"]=(g.edge.sum()-g.edge.max())/(g.size()-1)
    a.reset_index().to_csv(OUT/"style.csv",index=False)


if __name__=="__main__":main()
