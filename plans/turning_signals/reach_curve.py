"""How many reminders are needed? Keep the same runs and only truncate what is visible."""
from turns import *
from pairing import combined,bounds,load_sets,PERIODS
from landmarks import Frame

CHECKS=[("primary","core",3,.03),("exact","core",0,.03),("tight","core",1,.01),
        ("loose","core",5,.05),("intraday","daily",3,.03),("intraday_loose","daily",5,.05)]


def sets_by_run(q,sets,period,side):
    f=Frame(q,period,side)
    lo=0 if period=="old" else q.span("full")[0]
    result={}
    for rule in ["original","plus","balanced","watch"]:
        z,d=combined(*(r[(r%q.T>=lo)&(r%q.T<f.right)] for r in sets[rule]))
        i,j=bounds(z,d,q.T)
        use=(d[i]==side)&(z[i]%q.T>=f.left)
        count=(j-i+1)[use]
        same=z[np.repeat(use,j-i+1)]
        first=np.cumsum(count)-count
        assert np.array_equal(z[i[use]],same[first])
        result[rule]=(same,first,count)
    return result


def run():
    q=Study();sets=load_sets(True,longer=True)
    curve=[];sensitivity=[];masks=[]
    for period in PERIODS:
        for side in [1,-1]:
            meta=dict(period=period,side=side)
            sources=sets_by_run(q,sets,period,side)
            z,i,n=sources["balanced"]
            use=n>1
            for label,definition,radius,th in CHECKS:
                frame=Frame(q,period,side,definition,radius,th)
                for rule,(zz,idx,count) in sources.items():
                    assert np.array_equal(z[i],zz[idx])
                    hits=frame.match(zz)>=0
                    runs=np.logical_or.reduceat(hits,idx)
                    sensitivity.append(dict(**meta,rule=rule,criterion=label,radius=radius,threshold=th,
                        candles=definition,groups=int(use.sum()),alerts=int(count[use].sum()),hits=int(runs[use].sum()),
                        rate=runs[use].mean(),first=hits[idx[use]].mean(),last=hits[(idx+count-1)[use]].mean()))
                del frame
            hits=Frame(q,period,side).match(z)>=0
            pos=np.arange(len(z))-np.repeat(i,n)+1
            ordinal=np.minimum.reduceat(np.where(hits,pos,99999),i)
            keys=[1,2,3,4,5,6,8,10,15,20,0]
            for k in keys:
                keep=np.minimum(n,k if k else n)
                idx=i+keep-1
                yes=ordinal<=keep
                curve.append(dict(**meta,limit=k,groups=int(use.sum()),total=int(n[use].sum()),
                    alerts=int(keep[use].sum()),reached=int(yes[use].sum()),rate=yes[use].mean(),
                    remaining=int(((~yes)&use).sum()),last=hits[idx[use]].mean(),avg=keep[use].mean()))
            for count in [1,2,3,4,5,6]:
                mask=n==count if count<6 else n>=6
                if not mask.any():continue
                last=hits[i+n-1]
                masks.append(dict(**meta,count=count,groups=int(mask.sum()),alerts=int(n[mask].sum()),
                        m=int(((ordinal<99999)&mask).sum()),any_hit=(ordinal[mask]<99999).mean(),
                        first=hits[i[mask]].mean(),last=last[mask].mean(),both=(last&hits[i])[mask].mean(),
                        one_only=int((hits[i]&~last&mask).sum()),last_only=int((~hits[i]&last&mask).sum())))
        print("sensitivity",period,flush=True)
    save(pd.DataFrame(curve),"reminders")
    save(pd.DataFrame(sensitivity),"run_sensitivity")
    save(pd.DataFrame(masks),"run_length")
    print(pd.DataFrame(curve).query("period=='test' and limit in [1,2,3,5,10,0]").round(4).to_string(index=False))
    print(pd.DataFrame(sensitivity).query("period=='test' and rule=='balanced'").round(4).to_string(index=False))


if __name__=="__main__":run()
