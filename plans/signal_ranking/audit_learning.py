"""Audit the generalization check and independently solve the weighted ridge objective."""
import numpy as np
import pandas as pd
from events import FEATURES,HERE,OUT,PRIOR,dump,loadpan
from data import RULES
from models import fit
from ledger import market_marks
from verify import labels,ledger


def independent_fit(tr,center):
    # Independently form a weighted, augmented least-squares design; LAPACK SVD solution.
    columns=FEATURES+["net"];xy=tr[columns].copy()
    size=tr.groupby("t").t.transform("size")
    if center:
        xy=xy-xy.groupby(tr.t).transform("mean")
        xy=xy[size>1];size=size[size>1]
    wt=1/size.to_numpy();wt/=wt.sum()
    arr=xy.to_numpy();mu=np.average(arr,axis=0,weights=wt);arr=arr-mu
    x=arr[:,:-1];sd=np.sqrt(np.average(x**2,axis=0,weights=wt));sd[sd<=1e-10]=1.
    design=np.vstack([(x/sd)*np.sqrt(wt[:,None]),np.eye(len(FEATURES))*np.sqrt(.1)])
    target=np.r_[arr[:,-1]*np.sqrt(wt),np.zeros(len(FEATURES))]
    beta=np.linalg.lstsq(design,target,rcond=None)[0]
    return beta


def main():
    names,dates,pan=loadpan("all");sig=np.memmap(PRIOR/"full_signals.bin",dtype="i1",mode="r",shape=(len(dates),len(names),6))
    events=pd.read_parquet(OUT/"events.parquet")
    coeff=pd.read_csv(HERE/"coefficients.csv");worst=0.
    for (year,model),rows in coeff.groupby(["year","model"]):
        cut=dates.searchsorted(f"{year}-01-01")
        tr=events[(events["rank"]<=(100 if model=="ridge100" else 20))&(events.t<cut)&events.exit.between(0,cut-1)]
        beta=independent_fit(tr,model!="pooled20");given=rows.set_index("feature").loc[FEATURES,"coefficient"].to_numpy()
        worst=max(worst,np.max(abs(given-beta)))
    assert worst<1e-10
    marks,stale=market_marks(pan);audits=[];counts={}
    for rule,name in enumerate(RULES):
        d=events[events["rank"]<=20] if rule==2 else pd.read_parquet(OUT/f"{name}_events.parquet")
        n,err=labels(d,pan,sig,len(dates),rule);counts[name]=dict(rows=len(d),closed=n,error=err)
        lm={(e.t,e.j):(e.exit,e.net) for e in d.itertuples()}
        for stage in ["continuous","main"]:
            result,_=ledger(f"transfer_{name}_{stage}",dates,names,marks,stale,lm)
            audits.append(dict(rule=name,run=stage,**result))
    dump(HERE/"transfer_checks.json",dict(independent_weight_error=worst,labels=counts,accounts=audits))
    print("Independent model and six-rule ledgers checked",worst,sum(a["daily"] for a in audits))


if __name__=="__main__":main()
