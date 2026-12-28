"""Distinguish a pattern's near-turn association from its forward return."""
from efi_events import *
from efi_daily import PRIMARY
from efi_stats import hac,safe,blocks
from landmarks import Frame
from pairing import load_sets


def positions(q,data,period,side):
    lo,hi=q.span(period)
    sel=(data["t"]>=lo+20)&(data["t"]<hi-21)&(data["code"]*side>0)
    f=data[sel];ids=f["s"].astype("i4")*q.T+f["t"]
    code=side*f["code"]
    states={"rule":code==4,"rest":code!=4,"one":code>=2,"away":code==1,"twice":code>=3,
            "one_only":code==2,"slow":code==3}
    result=[]
    for ref,radius,price,label in [("core",3,.03,"main"),("core",1,.01,"strict"),
            ("core",0,.03,"exact"),("daily",3,.03,"intraday")]:
        frame=Frame(q,period,side,ref,radius,price)
        assert np.array_equal(ids,frame.subset(ids))
        hits=frame.match(ids)
        live=hits>=0
        t=f["t"]-frame.left
        per={}
        for k,m in states.items():
            n=np.bincount(t[m],minlength=frame.width)
            yes=np.bincount(t[m&live],minlength=frame.width)
            per[k]=(n,yes,safe(yes,n))
        for key,(left,right) in PRIMARY.items():
            n,x,a=per[left];m,y,b=per[right]
            paired=np.isfinite(a)&np.isfinite(b)
            e=hac(a-b,40)
            result.append(dict(period=period,side=side,criterion=label,pair=key,left=a[paired].mean(),
                     right=b[paired].mean(),left_n=int(n[paired].sum()),right_n=int(m[paired].sum()),
                     hits=int(x[paired].sum()),**e))
        del frame
    return result


def overlay(q,sets,period):
    """Same-clock intersection. No last signal is used and windows are never extended."""
    st=state().reshape(-1);lo,hi=q.span(period)
    rows=[]
    for side in SIDES:
        j=int(side<0)
        frame=Frame(q,period,side)
        for k in ["original","balanced"]:
            z=q.restrict(sets[k][j],period,right=1)
            a=st[z];typ=a["code"]*side
            valid=(a["flags"]&MASK)!=0
            for n in H:
                tradable=z%q.T+n<hi
                e=z[tradable];use=np.flatnonzero(tradable)
                clear=(q.flat["flag"][e+n]&VALID)>0
                for t in range(1,n+1):clear&=(q.flat["flag"][e+t]&BLOCK)==0
                loc=use[clear&q.traded(e,side)]
                zz=z[loc];r=q.flat["cl"][zz+n]/q.flat["op"][zz+1]-1
                gross,net=direction(r,side)
                for name,bit in [("all",valid),("sign",valid&(typ>0)),("toward",valid&(typ>=2)),
                              ("twice",valid&(typ>=3)),("full",valid&(typ==4))]:
                    target=frame.subset(z[bit]);keep=bit[loc]
                    t=zz[keep]%q.T-lo
                    groups=np.bincount(t)
                    date=safe(np.bincount(t,weights=gross[keep]),groups)
                    other=(valid&~bit)[loc]
                    comparable=(valid&(typ>0)&~bit)[loc]
                    def mean(v):
                        days=zz[v]%q.T-lo
                        return safe(np.bincount(days,weights=gross[v],minlength=hi-lo-n),
                                    np.bincount(days,minlength=hi-lo-n))
                    vs=hac(mean(keep)-mean(other),max(20,2*n))
                    vs_sign=hac(mean(keep)-mean(comparable),max(20,2*n))
                    rows.append(dict(period=period,side=side,version=k,horizon=n,screen=name,
                         raw=int(bit.sum()),n=int(keep.sum()),dates=int((groups>0).sum()),
                         event_ret=gross[keep].mean() if len(t) else None,
                         date_ret=np.nanmean(date) if len(t) else None,
                         paired_days=vs["days"],delta=vs["diff"],ci_low=vs["lo"],ci_high=vs["hi"],
                         sign_days=vs_sign["days"],vs_sign=vs_sign["diff"],sign_low=vs_sign["lo"],sign_high=vs_sign["hi"],
                         win=(gross[keep]>1.e-12).mean() if len(t) else None,
                         near_n=len(target),near=int((frame.match(target)>=0).sum())))
        del frame
    return rows


def main():
    q=Study();data=events();sets=load_sets(True,longer=True);a=[];b=[]
    for period in ["test","early","late","old"]:
        for side in SIDES:a+=positions(q,data,period,side)
        b+=overlay(q,sets,period)
        print(period,len(b),flush=True)
    d=pd.DataFrame(a);save(d,"turn_differences");save(pd.DataFrame(b),"overlay")
    print(d.query("period=='test' and criterion=='main'")["side pair left right diff lo hi".split()].round(6).to_string(index=False))


if __name__=="__main__":main()
