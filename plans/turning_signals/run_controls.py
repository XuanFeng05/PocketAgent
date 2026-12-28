"""Conditional timing controls and resampling with stocks on the same dates kept together."""
from turns import *
from pairing import combined,load_sets,bounds,PERIODS
from landmarks import Frame
from turn_coverage import no_hit


def draw_blocks(dates,block,seed,count=5000):
    """Cluster on the market session of the first alert. No intraday stock resampling."""
    b=(dates-dates.min())//block
    keys,group=np.unique(b,return_inverse=True)
    rng=np.random.default_rng(seed)
    weights=rng.multinomial(len(keys),np.full(len(keys),1./len(keys)),size=count)
    totals=weights@np.bincount(group)
    return weights,totals,group


def intervals(a,block,keys):
    w,scale,g=draw_blocks(a.start.to_numpy(),block,seed=202612+block)
    out=[]
    for key in keys:
        x=a[key].to_numpy(float)
        sims=(w@np.bincount(g,weights=x))/scale
        lo,hi=np.quantile(sims,[.025,.975])
        out.append(dict(measure=key,block=block,clusters=w.shape[1],n=len(x),center=x.mean(),low=lo,high=hi))
    return out


def compare(q,period,sets):
    fs={s:Frame(q,period,s) for s in (1,-1)}
    f=fs[1]
    start=0 if period=="old" else q.span("full")[0]
    def stream(name):
        return combined(*(r[(r%q.T>=start)&(r%q.T<f.right)] for r in sets[name]))
    base,dir0=stream("original")
    z,d=stream("balanced")
    i,j=bounds(z,d,q.T)
    oi,oj=bounds(base,dir0,q.T)
    assert np.array_equal(base[oi],z[i])
    added=~np.isin(z,base)
    parts=[]
    for k in np.flatnonzero(z[i]%q.T>=f.left):
        s=int(d[i[k]]);frame=fs[s];a=z[i[k]];stock=a//q.T
        stop=z[j[k]+1] if j[k]+1<len(z) and z[j[k]+1]//q.T==stock else stock*q.T+f.right
        axis=np.arange(a,stop,dtype="i4")
        pos=z[i[k]:j[k]+1]-a
        legacy=base[oi[k]:oj[k]+1]-a
        raw=q.f.reshape(-1)[axis]
        allowed=q.traded(axis,s)&((raw["mask"]&ELIG)!=0)
        good=frame.match(axis)>=0
        assert (good<=allowed).all()
        old=good[legacy].any()
        after=good[pos].any()
        added_n=added[i[k]:j[k]+1].sum()
        allowed[legacy]=False
        same=allowed&(raw["d"]*s<0)
        assert (allowed[pos]==same[pos]).all()
        strictly_after=np.logical_and(axis>=a+1,same)
        assert np.array_equal(strictly_after,same)
        parts.append((stock,a%q.T,s,len(pos),added_n,allowed[pos].sum(),len(axis),
               old,after,good[pos[-1]],good[legacy[-1]],good[pos[0]],
               allowed.sum(),(allowed&good).sum(),same.sum(),(same&good).sum(),
               len(pos)>1,stop<stock*q.T+f.right))
    columns="s start side count added placed days raw hit last old_last first pool m same m2 repeat closed".split()
    x=pd.DataFrame(parts,columns=columns)
    x["random"]=np.where(x.raw,1.,1-no_hit(x.pool,x.placed,x.m))
    x["random_same"]=np.where(x.raw,1.,1-no_hit(x.same,x.placed,x.m2))
    x["lift"]=x.hit.astype(float)-x.raw
    x["edge"]=x.hit.astype(float)-x.random_same
    x["end_lift"]=x["last"].astype(float)-x.old_last
    x["year"]=q.years[x.start]
    return x.assign(period=period)


def summary():
    q=Study();sets=load_sets(True,longer=True)
    runs=pd.read_parquet(OUT/"same_runs.parquet")
    result=[];years=[];tables=[];raw=[]
    cols=["hit","last","lift","edge","end_lift"]
    for period in PERIODS:
        x=compare(q,period,sets)
        raw.append(x)
        v=runs[runs.period==period]
        assert len(x)==len(v)
        for k,l in (("s","s"),("start","start"),("hit","balanced_hit"),("last","balanced_last"),
                ("count","balanced_n"),("closed","confirm"),("raw","original_hit")):
            assert np.array_equal(x[k].to_numpy(),v[l].to_numpy())
        for s in (1,-1):
            z=x[x.side==s]
            cases={"all":z,"repeat":z[z.repeat],"closed_repeat":z[z.repeat&z.closed],
                   "added":z[z.added>0],"equal_two":z[z["count"]==2]}
            for scope,a in cases.items():
                meta=dict(side=s,period=period,scope=scope)
                tables.append(dict(**meta,n=len(a),raw=a.raw.mean(),random=a.random.mean(),
                  random_same=a.random_same.mean(),first=a["first"].mean(),
                  old_last=a.old_last.mean(),added=a.added.sum(),placed=a.placed.sum(),
                  start_dates=a.start.nunique(),**{c:a[c].mean() for c in cols}))
                if period in ("test","full","old") and scope in ("all","repeat"):
                    for block in (60,120,250):
                        result.extend([dict(**meta,**r) for r in intervals(a,block,cols)])
                    for yr,b in a.groupby("year"):
                        years.append(dict(**meta,year=yr,n=len(b),raw=b.raw.mean(),
                          random=b.random_same.mean(),**{c:b[c].mean() for c in cols}))
        print(period,len(x),flush=True)
    pd.concat(raw,ignore_index=True).to_parquet(OUT/"timing_by_run.parquet",index=False)
    save(pd.DataFrame(years),"timing_years")
    save(pd.DataFrame(tables),"timing")
    save(pd.DataFrame(result),"uncertainty")
    print(pd.DataFrame(tables).query("period=='test' and scope in ['repeat','all']").round(4).to_string(index=False))
    print(pd.DataFrame(result).query("period=='test' and scope=='repeat' and block==120").round(4).to_string(index=False))


if __name__=="__main__":summary()
