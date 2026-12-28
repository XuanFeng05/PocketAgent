"""Three separate questions: opportunity recall, per-alert accuracy and run coverage."""
from turns import *
from pairing import load_sets,combined,bounds,NAMES,PERIODS
from landmarks import Frame,DEFS


def no_hit(n,k,m):
    """Exact hypergeometric probability for selecting none of m designated places."""
    n=np.asarray(n);k=np.asarray(k);m=np.asarray(m)
    assert ((0<=k)&(k<=n)&(0<=m)&(m<=n)).all()
    probability=np.ones(n.shape,float)
    for j in range(int(m.max(initial=0))):
        active=m>j
        probability[active]*=np.clip(1.-k[active]/(n[active]-j),0.,1.)
    return probability


class Control:
    def __init__(self,f):
        q=f.q
        self.q=q;self.f=f
        dates=q.years[f.left:f.right]
        self.yr0=int(dates.min())
        self.nyear=int(dates.max()-dates.min()+1)
        allowed=((q.f["mask"][:,f.left:f.right]&ELIG)>0)&(
            (q.bars["flag"][:,f.left+1:f.right+1]&(BUY if f.side==1 else SELL))>0)
        self.volume=len(allowed)
        self.avail=allowed.sum(0)
        self.eligible=int(((q.f["mask"][:,f.left:f.right]&ELIG)>0).sum())
        # Sum directly over each contiguous calendar-year block.
        self.company=np.add.reduceat(allowed,np.r_[0,1+np.flatnonzero(np.diff(dates)!=0)],axis=1,
                                     dtype=np.int32).reshape(-1)
        self.pool=allowed.reshape(-1)
        ids=f.candidates
        self.dates=ids%q.T-f.left
        cell=f.pos*self.nyear+(q.years[ids%q.T]-self.yr0)
        key,count=np.unique(cell,return_counts=True)
        self.group=key//self.nyear;self.count=count
        self.cell=f.targets.s.to_numpy()[self.group]*self.nyear+key%self.nyear

    def expected(self,ids):
        """Hold executed prompt count exactly within a company-year or day."""
        f,q=self.f,self.q
        z=f.subset(ids);z=z[self.pool[f.local(z)]]
        sy=(z//q.T)*self.nyear+q.years[z%q.T]-self.yr0
        nn=np.bincount(sy,minlength=len(self.company))
        mm=no_hit(self.company[self.cell],nn[self.cell],self.count)
        missing=np.ones(f.n)
        np.multiply.at(missing,self.group,mm)
        stock=(1.-missing).mean()
        dt=np.bincount(z%q.T-f.left,minlength=f.width)
        miss_daily=np.ones(f.n)
        assert (dt<=self.avail).all()
        np.multiply.at(miss_daily,f.pos,1.-dt[self.dates]/self.avail[self.dates])
        return dict(random_stock=stock,random_date=(1.-miss_daily).mean(),entered=len(z),
                    max_places=self.eligible)


def score_groups(z,d,q,frames,label,period,gap=None):
    i,j=bounds(z,d,q.T,gap)
    count=j-i+1
    span=z[j]-z[i]
    same_prev=np.r_[False,z[i[1:]]//q.T==z[i[:-1]]//q.T]
    same_next=np.r_[z[i[1:]]//q.T==z[i[:-1]]//q.T,False]
    side=d[i]
    matched=np.zeros(len(z),bool)
    for k,f in frames.items():
        ix=d==k
        matched[ix]=f.match(z[ix])>=0
    tally=np.add.reduceat(matched,i,dtype=np.int32)
    out=[]
    for s in (1,-1):
        scopes=dict(all=np.ones(len(i),bool),repeat=count>=2,
               single=count==1,two=count==2,three=count==3,more=count>=4,
               inner=same_prev&same_next,repeat_inner=(count>=2)&same_prev&same_next,
               repeat20=(count>=2)&(span<=20),repeat_over20=(count>=2)&(span>20))
        for name,eligible in scopes.items():
            use=(side==s)&eligible
            if not use.any():continue
            first=matched[i][use];last=matched[j][use];anyhit=tally[use]>0
            out.append(dict(period=period,rule=label,side=s,scope=name,split=gap or 0,runs=int(use.sum()),
              alerts=int(count[use].sum()),median_count=np.median(count[use]),median_span=np.median(span[use]),
              hits=int(anyhit.sum()),hit_rate=anyhit.mean(),first=first.mean(),last=last.mean(),
              random_in_run=(tally[use]/count[use]).mean(),first_hits=int(first.sum()),last_hits=int(last.sum()),
              added_vs_first=int((anyhit&~first).sum()),lost_vs_all=int((anyhit&~last).sum()),
              lost_pct=float((anyhit&~last).sum()/max(1,anyhit.sum())),
              first_only=int((first&~last).sum()),last_only=int((~first&last).sum()),both=int((last&first).sum())))
    return out


def reach(f,signals):
    ids=f.subset(signals)
    ids=ids[f.q.traded(ids,f.side)]
    reference=f.match(ids)
    good=reference>=0
    p=reference[good];ds=ids[good]+1-f.piv[p]
    value=np.full(f.n,40,dtype=int)
    np.minimum.at(value,p,ds)
    answered=value<40
    x=f.targets.copy()
    x["first_offset"]=np.where(answered,value,99)
    x["hit"]=answered
    x["early"]=value<0
    x["on"]=value==0
    x["late"]=(value>0)&answered
    x["chance"]=False
    x.loc[np.unique(f.pos),"chance"]=True
    return x


def basic():
    q=Study();sets=load_sets(True,longer=True)
    rows=[];run_scores=[];details=[];sensitivity=[];collapse=[]
    for period in PERIODS:
        fs={s:Frame(q,period,s) for s in (1,-1)}
        for s,f in fs.items():
            compare=Control(f)
            for label,pair in sets.items():
                ids=pair[int(s==-1)]
                scores=f.score(ids)
                extra=compare.expected(ids)
                found=reach(f,ids)
                assert scores["hits"]==found.hit.sum()
                rows.append(dict(period=period,rule=label,side=s,**scores,**extra,
                    stocks=len(np.unique(f.subset(ids)//q.T)),per250=scores["n"]/extra["max_places"]*250,
                    before=int(found.early.sum()),on=int(found.on.sum()),after=int(found.late.sum())))
                if period in ("full","old"):
                    details.append(found.assign(period=period,rule=label))
            del compare
        for label,pair in sets.items():
            z,d=combined(*(fs[1].subset(raw) for raw in pair))
            for gap in [None,20]:
                run_scores+=score_groups(z,d,q,fs,label,period,gap)
            i,j=bounds(z,d,q.T)
            for kind,k in [("first",i),("last",j)]:
                for side,f in fs.items():
                    score=f.score(z[k[d[k]==side]])
                    collapse.append(dict(period=period,rule=label,side=side,kind=kind,**score))
        del fs
        print("coverage",period,flush=True)
    save(pd.DataFrame(rows),"coverage")
    save(pd.DataFrame(run_scores),"runs")
    save(pd.DataFrame(collapse),"collapsed")
    pd.concat(details,ignore_index=True).to_parquet(OUT/"target_scores.parquet",index=False)
    print(pd.DataFrame(rows).query("period=='test'")[
       "side rule n targets hits recall yield100 precision random_stock random_date".split()].round(5).to_string(index=False))


def variations():
    q=Study();sets=load_sets(True,longer=True);rows=[]
    tests=[
        ("primary","core",3,.03,"both",False),("exact","core",0,.03,"both",False),
        ("tight","core",1,.01,"both",False),("wide","core",5,.05,"both",False),
        ("in1","core",1,.03,"both",False),("time","core",3,2.,"both",False),
        ("before","core",3,.03,"before",False),("after","core",3,.03,"after",False),
        ("clean","core",3,.03,"both",True),("intraday","daily",3,.03,"both",False),
        ("fast","near10",3,.03,"both",False),("slow","near40",3,.03,"both",False)]
    for period in ["full","test","old","late"]:
        for label,kind,radius,threshold,timing,clean in tests:
            for side in [1,-1]:
                f=Frame(q,period,side,kind,radius,threshold,timing,clean)
                for name,pair in sets.items():
                    z=pair[int(side==-1)]
                    if clean:z=z[q.stocks.metadata.to_numpy()[z//q.T]]
                    rows.append(dict(rule=name,period=period,side=side,test=label,
                        kind=kind,span=radius,price=threshold,**f.score(z)))
                del f
        print("sensitivity",period,flush=True)
    save(pd.DataFrame(rows),"sensitivity")


if __name__=="__main__":
    basic();variations()
