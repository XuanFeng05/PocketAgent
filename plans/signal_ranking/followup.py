"""Frozen shallow nonlinear and abstention studies after the primary rank test."""
import hashlib
import numpy as np
import pandas as pd
from events import FEATURES,HERE,OUT,loadpan
from models import fit

FILTERS=["gate_ridge","gate_median","gate_week","gate_foresight",*(f"gate_hash{i}" for i in range(1,11)),*(f"half_hash{i}" for i in range(1,11))]
EXTRA=["tree",*FILTERS]


def tree(x,y,w,depth,record):
    avg=np.average(y,weights=w);best=None;loss=np.sum(w*(y-avg)**2)
    if depth<2:
        for k in range(x.shape[1]):
            for cut in np.unique(np.quantile(x[:,k],[.25,.5,.75])):
                left=x[:,k]<=cut
                if min(left.sum(),(~left).sum())<40:continue
                other=~left
                current=sum(np.sum(w[m]*(y[m]-np.average(y[m],weights=w[m]))**2) for m in (left,other))
                if current<loss-1e-14:loss=current;best=(k,cut,left)
    if best is None:
        record.append(dict(depth=depth,feature="leaf",threshold=None,size=len(y),score=avg))
        return float(avg)
    k,cut,left=best
    record.append(dict(depth=depth,feature=FEATURES[k],threshold=cut,size=len(y),score=avg))
    return (k,cut,tree(x[left],y[left],w[left],depth+1,record),tree(x[~left],y[~left],w[~left],depth+1,record))


def predict(node,x):
    if not isinstance(node,tuple):return np.full(len(x),node)
    k,cut,a,b=node
    return np.where(x[:,k]<=cut,predict(a,x),predict(b,x))


def uniform(seed,day,symbol):
    data=f"abstention|{seed}|{day}|{symbol}".encode()
    return int.from_bytes(hashlib.sha256(data).digest()[:8],"big")/2**64


def build(source,dates):
    d=source[source["rank"]<=20].copy();records=[]
    for col in FILTERS:
        d[col]=False
    for year in range(2017,2027):
        cutoff=dates.searchsorted(f"{year}-01-01")
        tr=d[(d.t<cutoff)&d.exit.between(0,cutoff-1)].dropna(subset=FEATURES+["net"])
        mask=d.year.eq(year)
        beta,mu,sd=fit(tr,False)
        w=1/tr.groupby("t").t.transform("size").to_numpy();x=tr[FEATURES].to_numpy();y=tr.net.to_numpy()
        intercept=np.average(y,weights=w)
        train_score=(x-mu)/sd@beta+intercept
        prob=np.mean(train_score>0)
        xx=d.loc[mask,FEATURES].to_numpy()
        scores=(xx-mu)/sd@beta+intercept
        d.loc[mask,"gate_ridge"]=scores>0
        d.loc[mask,"gate_median"]=scores>=np.median(train_score)
        d.loc[mask,"tree"]=predict(tree(x,y,w,0,log:=[]),xx)
        for row in log:records.append(dict(year=year,train_pass=prob,**row))
        for seed in range(1,11):
            draws=np.asarray([uniform(seed,day,symbol) for day,symbol in d.loc[mask,["date","symbol"]].itertuples(index=False)])
            d.loc[mask,f"gate_hash{seed}"]=draws<prob
            d.loc[mask,f"half_hash{seed}"]=draws<.5
    d["gate_week"]=d.weekly_ema13_slope.gt(0)&d.weekly_ema26_slope.gt(0)
    d["gate_foresight"]=d.terminal.gt(0)
    return d[d.year>=2017],pd.DataFrame(records)


def main():
    _,dates,_=loadpan("all")
    scored,log=build(pd.read_parquet(OUT/"events.parquet"),dates)
    log.to_csv(HERE/"followup_fits.csv",index=False,encoding="utf-8-sig")
    with (OUT/"orders.txt").open() as src,(OUT/"all_orders.txt").open("w") as out:
        out.write(src.read())
        for t,g in scored.groupby("t"):
            for model in EXTRA:
                sub=g.sort_values(["tree","rank"],ascending=[False,True]) if model=="tree" else g[g[model].eq(True)].sort_values("rank")
                print(t,model,len(sub),*sub.j,file=out)
    scored.to_parquet(OUT/"gated.parquet",index=False)


if __name__=="__main__":main()
