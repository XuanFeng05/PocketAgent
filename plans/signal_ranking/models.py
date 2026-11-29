"""Yearly ridge fits using only fully realized opportunities at each historical cutoff."""
import numpy as np
import pandas as pd
from events import FEATURES,HERE,OUT,loadpan
from formation import neutral_order

MODELS=["ridge20","ridge100","pooled20"]
FIXED=["baseline",*MODELS,*(f"hash{k}" for k in range(1,11)),"hindsight"]


def fit(train,center):
    x=train[FEATURES].to_numpy();y=train.net.to_numpy()
    days=train.t.to_numpy()
    _,groups=np.unique(days,return_inverse=True);counts=np.bincount(groups)
    w=1/counts[groups]
    if center:
        avg=np.stack([np.bincount(groups,weights=v)/counts for v in x.T],axis=1)
        x=x-avg[groups]
        y=y-(np.bincount(groups,weights=y)/counts)[groups]
        keep=counts[groups]>1
        x,y,w=x[keep],y[keep],w[keep]
    w=w/w.sum()
    mu=w@x;sd=np.sqrt(w@((x-mu)**2));sd=np.where(sd>1e-10,sd,1.)
    z=(x-mu)/sd
    beta=np.linalg.solve((z*w[:,None]).T@z+.1*np.eye(x.shape[1]),(z*w[:,None]).T@(y-w@y))
    return beta,mu,sd


def build(d,dates):
    top=d[d["rank"]<=20].copy()
    coefs=[]
    for year in range(2017,2027):
        start=dates.searchsorted(f"{year}-01-01")
        for name in MODELS:
            usable=d[(d["rank"] <= (100 if name=="ridge100" else 20)) & (d.exit>=0)&(d.exit<start) & (d.t<start)].dropna(subset=FEATURES+["net"])
            beta,mu,sd=fit(usable,name!="pooled20")
            mask=top.year==year
            z=(top.loc[mask,FEATURES].to_numpy()-mu)/sd
            top.loc[mask,name]=z@beta
            coefs.extend(dict(year=year,model=name,feature=f,coefficient=b,mean=m,scale=s,events=len(usable),
                              training_conflict_days=int((usable.groupby("t").size()>=2).sum()),last_exit=str(dates[usable.exit.max()].date()))
                         for f,b,m,s in zip(FEATURES,beta,mu,sd))
    return top[top.year>=2017].copy(),pd.DataFrame(coefs)


def main():
    names,dates,_=loadpan("all")
    d=pd.read_parquet(OUT/"events.parquet")
    top,coef=build(d,dates)
    coef.to_csv(HERE/"coefficients.csv",index=False,encoding="utf-8-sig")
    top["baseline"]=-top["rank"]
    for k in range(1,11):top[f"hash{k}"]=-neutral_order(names,k)[top.j]
    # Foresight includes open positions at the final local mark. For isolated windows ending
    # in 2021 or 2025 the oracle still knows later exits; keep it solely as a hindsight diagnostic.
    top["hindsight"]=top.terminal.fillna(-2.)
    top.to_parquet(OUT/"scored.parquet",index=False)
    with (OUT/"orders.txt").open("w") as f:
        for t,g in top.groupby("t",sort=True):
            for model in FIXED:
                order=g.sort_values([model,"rank"],ascending=[False,True]).j
                print(t,model,len(order),*order,file=f)
    print(coef.groupby("model").events.agg(["min","max"]).to_string())


if __name__=="__main__":main()
