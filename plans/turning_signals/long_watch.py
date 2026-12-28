"""Extend a run only as fresh, materially more extreme closes arrive. No extra reversals."""
from turns import *
from pairing import combined,bounds,load_sets
from prompts import past
from itertools import product
from direction import forward,isolated
from landmarks import Frame


def candidates(q,side,era,sets):
    lo,hi=q.span(era)
    z,d=combined(*(q.restrict(r,era) for r in sets["plus"]))
    i,j=bounds(z,d,q.T)
    start=z[i];direction=d[i]
    rows=[]
    for begin in range(0,q.S,64):
        stop=min(q.S,begin+64)
        x=q.bars[begin:stop,:hi]
        c=np.where((x["flag"]&VALID)>0,x["cl"]*side,np.inf)
        feat=q.f[begin:stop,:hi]
        at=(feat["mask"]&ELIG)!=0
        at&=feat["d"]*side<0
        at[:,:lo]=False
        labels=np.arange(begin,stop,dtype="i4")[:,None]*q.T+np.arange(hi,dtype="i4")
        gi=np.searchsorted(start,labels,side="right")-1
        active=(gi>=0)&(start[gi]//q.T==labels//q.T)&(direction[gi]==side)
        valid=active&at
        if not valid.any():continue
        fresh=np.zeros_like(at);longer=fresh.copy()
        fresh[valid]=c[valid]<past(c,20)[valid]
        longer[valid]=c[valid]<past(c,60)[valid]
        record=np.zeros_like(at)
        group=gi[active]
        seq=c[active]
        cum=pd.Series(seq).groupby(group,sort=False).cummin().to_numpy()
        record[active]=np.r_[True,(group[1:]!=group[:-1])|(seq[1:]<cum[:-1])]
        original=np.isin(labels,z[d==side],kind="sort")
        take=original|(valid&(record|fresh|longer))
        m=feat["mask"][take]
        large=(m&((LOW10|LOWATR) if side==1 else (HIGH10|HIGHATR)))!=0
        rows.append(pd.DataFrame(dict(id=labels[take],gi=gi[take],c=x["cl"][take],base=original[take],
                     record=record[take],new20=fresh[take],new60=longer[take],large=large)))
    df=pd.concat(rows,ignore_index=True)
    assert np.array_equal(df.loc[df.base,"id"].to_numpy(),z[d==side])
    assert (df.id.diff().dropna()>0).all()
    ids=df.id.to_numpy()
    feat=q.f.reshape(-1)[ids];m=feat["mask"]
    extreme=(m&(LOW10 if side==1 else HIGH10))!=0
    volume=(m&UPVOL)!=0
    gate=q.tape.cal["gate" if side==1 else "hot"].to_numpy()[ids%q.T]
    for k,v in {"move5":-side*feat["move"]>=.05,"move7":-side*feat["move"]>=.07,
                "dist15":-side*feat["d"]>=.15,"dist20":-side*feat["d"]>=.20,
                "atr4":-side*feat["z"]>=4,"volume":extreme&(~volume if side==1 else volume),
                "market":gate}.items():
        df[k]=df.new60&v
    return df


def extend(df,kind,step,large):
    """Best reported price resets when the direction changes. Gap includes all original alerts."""
    gate=df[kind].to_numpy().copy()
    if large:gate&=df.large.to_numpy()
    p=df[df.base|gate]
    last_g=-1;add=[]
    for v,g,c,keep in p[["id","gi","c","base"]].itertuples(index=False,name=None):
        if g!=last_g:
            assert keep
            last_g=g;latest=v;best=c
        elif keep:
            latest=v
            best=min(best,c) if step<0 else max(best,c)
        elif v-latest>=2 and ((step<0 and c<=best*(1+step/100.)) or (step>0 and c>=best*(1+step/100.))):
            latest=v;best=c;add.append(v)
    return np.asarray(add,dtype="i4")


def voice(q,sets,side,era):
    df=candidates(q,side,era,sets)
    df.to_parquet(OUT/(SIDES[side]+"_watch_"+era+".parquet"),index=False)
    return df


def rank(q,sets,side,barrier):
    f=Frame(q,"early",side)
    a=side==-1
    base=f.subset(sets["original"][int(a)])
    df=voice(q,sets,side,"early")
    waves=pd.read_parquet(OUT/"same_waves.parquet",filters=[("period","==","early"),("side","==",side)])
    # Evaluation trims the last twenty sessions, so map groups by first alert, not row number.
    target=waves.s.to_numpy()*q.T+waves.best.to_numpy()
    key=df.set_index("id").gi
    close=waves.plus_any.to_numpy()
    rows=[];n=20 if side==1 else 60
    z,d=combined(*(q.restrict(v,"early") for v in sets["plus"]))
    i,j=bounds(z,d,q.T)
    trim=z%q.T<f.right
    ii,_=bounds(z[trim],d[trim],q.T)
    heads=z[trim][ii[waves.gi.to_numpy()]]
    gi=np.searchsorted(z[i],heads)
    assert (z[i[gi]]==heads).all() and (np.diff(gi)>0).all()
    assert (d[i[gi]]==side).all()
    assert np.all(z[i[gi]]//q.T==waves.s.to_numpy())
    options=list(product(("record","new20","new60"),(3,5,10),(True,False)))
    if side==-1:options+=list(product(("record","new20","new60"),(15,20),(True,False)))
    extras=("move5","move7","dist15","dist20","atr4","volume","market")
    options+=list(product(extras,(3,5,10),(False,)))
    for kind,step,large in options:
        config=dict(kind=kind,step=-step*side,large=large)
        raw=extend(df,**config)
        extra=f.subset(raw)
        pos=key.reindex(extra).to_numpy()
        assert (pos>=0).all()
        keep=np.isin(pos,gi)
        g=np.searchsorted(gi,pos[keep])
        at=extra[keep]
        gap=side*(q.flat["op"][at+1]/q.flat["op"][target[g]]-1)
        good=(abs(at+1-target[g])<=3)&(gap<=.03+1.e-9)&(gap>=-1.e-9)&q.traded(at,side)
        added=np.unique(g[good&~close[g]])
        changes,_=forward(q,barrier,extra,side,n,f.hi)
        effect=changes.net.mean()
        date_equal=changes.groupby("t").net.mean().mean()
        rows.append(dict(side=side,**config,stage=2 if kind in extras else int(step>10),
               n=len(extra),base=len(base),eligible=500<=len(extra)<=len(base),
               old_hits=int(close.sum()),new_hits=len(added),possible=len(close),hit=(close.sum()+len(added))/len(close),
               net=effect,by_date=date_equal,win=(changes.net>1.e-12).mean(),both=effect>0 and date_equal>0))
    d=pd.DataFrame(rows).sort_values(["new_hits","n","kind","large"],ascending=[False,True,True,True])
    save(d[d.stage==0],SIDES[side]+"_watch")
    save(d,SIDES[side]+"_watch_extended")
    print(side,len(df),flush=True)
    print(d[d.eligible&d.both].head(4).round(4).to_string(index=False),flush=True)
    def choose(t):
        return t[["kind","step","large"]].to_dict("records")[0] if len(t) else None
    original=choose(d[d.eligible&(d.stage==0)])
    watch=original or choose(d[d.eligible&(d.stage==1)])
    return dict(watch=watch,balanced=choose(d[d.eligible&d.both&(d.stage==2)]))


def deploy(q,sets,lock):
    data={}
    for side in [1,-1]:
        key=SIDES[side]
        base=sets["plus"][int(side==-1)]
        rules=lock[key]
        add={k:[] for k in rules}
        for era in ("full","old"):
            df=voice(q,sets,side,era)
            for label,config in rules.items():
                add[label].append(extend(df,**config) if config else np.empty(0,dtype="i4"))
        for label,v in add.items():
            extra=np.sort(np.concatenate(v))
            out=np.union1d(base,extra)
            assert len(out)==len(base)+len(extra)
            data[key+"_"+label]=out;data[key+"_"+label+"_only"]=extra
    np.savez(OUT/"swing.npz",**data)


def load_watch(include_extra=False):
    names=["watch","balanced"]
    if include_extra:names+=["watch_only","balanced_only"]
    with np.load(OUT/"swing.npz") as f:
        return {k:(f["buy_"+k],f["sell_"+k]) for k in names}


if __name__=="__main__":
    q=Study();sets=load_sets(True);barrier=isolated(q)
    lock={SIDES[side]:rank(q,sets,side,barrier) for side in (1,-1)}
    doc("watch_lock",lock);print(lock,flush=True)
    deploy(q,sets,lock)
