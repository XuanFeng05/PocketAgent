"""Describe opportunities forgone, drawdown sources, and extensions by realized exit reason."""
from evaluate import Ledger,LOOKUP
from extra import Extra
from stress import FOCUS
from sell import WHY,EXEC
from caps import Long,PLANS
from tape import np,pd,H,OUT,COST,drawdown


def contribution(s,key,z,region,idx):
    base=s.base
    early=z.path[-1]
    delta=early-base
    mask=idx[s.e]&s.active
    # Each initial slot x the inverse event size. Never use a count of trades as the time denominator.
    mult=1/s.n[s.e]/idx.sum()
    raw=z.price
    for sub in np.unique(z.reason[mask]):
        chosen=mask&(z.reason==sub)
        n=chosen.sum()
        kind=WHY[sub]
        yield dict(rule=key,period=region,reason_id=sub,reason=kind,cases=n,
            initial_wins=(base[chosen]>1e-8).sum(),final_wins=(early[chosen]>1e-8).sum(),
            realized=early[chosen].mean(),original=base[chosen].mean(),
            typical=np.median(early[chosen]),weight=mult[chosen].sum(),
            better=(delta[chosen]>1e-8).sum(),worse=(delta[chosen]<-1e-8).sum(),
            recovered=((base[chosen]>1e-8)&(early[chosen]<-1e-8)).sum(),
            saved=((base[chosen]<-1e-8)&(early[chosen]>1e-8)).sum(),
            improvement=np.sum(np.maximum(0,delta[chosen])*mult[chosen]),
            sacrifice=np.sum(np.maximum(0,-delta[chosen])*mult[chosen]),
            net=np.sum(delta[chosen]*mult[chosen]),stuck=(z.locked[chosen]>0).sum(),
            jump=z.gap[chosen].sum(),below10=(early[chosen]<-.1).sum(),
            below15=(early[chosen]<-.15).sum(),worst=early[chosen].min())


def main():
    l=Long();s=l.s;e=Extra(s)
    stats=[];examples=[];impact=[]
    for key in FOCUS:
        z=e.make(key)
        for region in ("full","old","recent"):
            area=s.events["is_"+region].to_numpy()
            stats+=list(contribution(s,key,z,region,area))
        marked=z.path[-1]
        mask=s.events.is_full.to_numpy()[s.e]&s.active
        order=np.argsort((marked-s.base)[mask])
        ids=np.flatnonzero(mask)[order]
        inspect=np.unique(np.r_[ids[:3],ids[-3:],np.argsort(np.where(mask,marked,1.))[:3],
                     np.flatnonzero(s.y.symbol.isin(["002230.SZ","002290.SZ"]))])
        for i in inspect:
            event=s.e[i]
            latest=z.day[i]-1
            hit=z.signal[i]-1
            raw=z.price[i]/s.t["rawscale"][latest,i] if s.t["quoted"][latest,i] else np.nan
            examples.append(dict(rule=key,index=i,symbol=s.y.symbol.iat[i],date=s.y.date.iat[i],
             entry=s.y.entry.iat[i],opening=s.y.initial.iat[i],exit_or_mark=s.t["dates"][event,latest],
             raw=raw,day=latest+1,trigger=s.t["dates"][event,hit] if hit>=0 else "",
             why=WHY[z.reason[i]],execution=EXEC[z.execution[i]],wait=z.locked[i],
             value=marked[i],base=s.base[i],delta=marked[i]-s.base[i]))
    for key in ["hold20","tp10","tp15","tp20","tp25","tp30","tpA2","tr15_8"]:
        for cap in [30,40,50,60]:
            z=l.apply(key,cap)
            for region in ["full","old","recent","late"]:
                events=l.subset(region,cap,False)
                sample=np.isin(s.e,events)&s.active
                for kind,test in [
                    ("early", (z.reason!=0)&(z.day<=20)),
                    ("late_gain",(z.reason!=0)&(z.day>20)),
                    ("still",z.reason==0),
                    ("winner20",s.base>1e-8),
                    ("loser20",s.base< -1e-8)]:
                    choice=sample&test
                    if not choice.any():continue
                    mult=1/s.n[s.e[choice]]/len(events)
                    y=z.path[-1,choice];x=s.base[choice]
                    impact.append(dict(period=region,rule=key,cap=cap,cohort=kind,
                     n=choice.sum(),weight=mult.sum(),new_ret=y.mean(),old_ret=x.mean(),
                     contribution=((y-x)*mult).sum(),gain=(y>x+1e-8).mean(),
                     extra_days=(z.day[choice].astype(float)-20).mean()))
    pd.DataFrame(stats).to_csv(OUT/"attribution.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(examples).to_csv(OUT/"examples.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(impact).to_csv(OUT/"extended_effect.csv",index=False,encoding="utf-8-sig")
    print(len(stats),len(examples),len(impact))


if __name__=="__main__":main()
