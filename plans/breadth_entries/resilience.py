"""Neighborhoods of the locked rule, episode definition and rolling origins, no winner search."""
from archive import Market,np,pd,OUT,HORIZONS
from engine import dates,market,anchors
from panels import load
from session_limits import guard


def spacing(idx,start,end,h,phase=0,gap=None):
    avail=start
    result=[]
    for i in idx:
        if i<avail:continue
        if i+h>=end:return np.asarray(result,dtype=int)
        if phase:
            phase-=1
            continue
        result.append(i)
        avail=i+(h if gap is None else gap)
    return np.asarray(result,dtype=int)


def collapse(idx,breaks):
    """Require a fixed stretch with no joint signal before re-arming."""
    if not len(idx):return idx
    return idx[np.r_[True,np.diff(idx)>breaks]]


def controls(s):
    return dict(events=len(s),opportunities=s.ret.count(),mean_names=s.n.mean(),
      ret=s.ret.mean(),win=s.wins.mean(),market=s.market.mean(),edge=s.edge.mean(),
      hit=(s.ret.dropna()>0).mean(),positive=(s.edge.dropna()>0).mean(),
      med=s.ret.median(),peer=s.peeredge.mean(),cash=s.cash.mean(),carry=s.carry.mean(),
      loss=s.writeoff.mean(),worst=s.carry.min(),mean_vs_pool=s.vs_pool.mean(),
      median_edge=s.edge.median(),win_delta=s.wingap.mean(),
      omitbest=(s.edge.sum()-s.edge.max())/(s.edge.count()-1) if s.edge.count()>1 else np.nan)


def cohort(m,p,h,period):
    l,r=dates(m,period)
    source=p[p.group=="discount_q"].set_index("t")
    source=source[(source.index>=l)&(source.index+h<r)].copy()
    pool=p[p.group=="normal"].set_index("t")
    source["vs_pool"]=source.ret-pool.ret
    return source


def grid(m,p,f,period,h):
    l,r=dates(m,period)
    d=cohort(m,p,h,period)
    rows=[]
    for b in [0.10,.125,.15,.175,.20,.225,.25,.275,.30,.35,.40]:
        for a in [0,.025,.05,.075,.10,.125,.15,.175,.20]:
            idx=np.flatnonzero((f.b.to_numpy()>=b)&(f.a.to_numpy()>=a))
            t=spacing(idx,l,r,h)
            if len(t):
                rows.append(dict(period=period,h=h,b=b,a=a,**controls(d.loc[t])))
    return rows


def phase_robust(m,p,f,period,h):
    l,r=dates(m,period)
    d=cohort(m,p,h,period)
    rows=[]
    raw=np.flatnonzero((f.b.to_numpy()>=.2)&(f.a.to_numpy()>=.10))
    idx=raw[(raw>=l)&(raw+h<r)]
    triggers={}
    for w in sorted(set([h,h+1,h+2,h+3,h+5,h+10,h+20,h+40])):
        triggers["gap"+str(w)]=spacing(idx,l,r,h,gap=w)
    for absent in (1,5,10,20,40):
        triggers["quiet"+str(absent)]=spacing(collapse(idx,absent),l,r,h)
    for k in (2,3,5):
        trigger=idx[np.r_[np.zeros(k-1,bool),(idx[k-1:]-idx[:1-k])==k-1]]
        triggers["consecutive"+str(k)]=spacing(trigger,l,r,h)
    triggers["every"]=idx
    for key,t in triggers.items():
        if len(t):
            rows.append(dict(period=period,h=h,clock=key,**controls(d.loc[t])))
    return rows


def rolling(m,p,f,period,h):
    """Every distinct sequence of anchors from monthly origins; maintain the raw count as a check."""
    l,r=dates(m,period)
    data=cohort(m,p,h,period)
    rows=[]
    for gate,trigger in {"b20":f.b>=.2,"dual":(f.b>=.2)&(f.a>=.1)}.items():
        idx=np.flatnonzero(trigger.to_numpy())
        for y in pd.date_range(m.days[l][:7]+"-01",m.dates[r-1]+pd.Timedelta(days=1),freq="MS"):
            start=m.index(y)
            end=m.index(y+pd.DateOffset(years=4))
            if start<l or end>r or y+pd.DateOffset(years=4)>m.dates[r-1]+pd.Timedelta(days=3):continue
            t=spacing(idx,start,end,h)
            if len(t)==0:continue
            rows.append(dict(period=period,gate=gate,start=y.date(),h=h,
                  sequence="|".join(map(str,t)),**controls(data.loc[t])))
    return rows


def annual(m,p,f,period,h):
    l,r=dates(m,period)
    data=cohort(m,p,h,period)
    t=anchors(f,l,r,h,0,"dual")
    q=data.loc[t].copy()
    q["year"]=m.dates[t].year
    rows=[]
    for yr in range(m.dates[l].year,m.dates[r-1].year+1):
        x=q[q.year==yr]
        rows.append(dict(period=period,h=h,year=yr,**controls(x)))
    return rows


def main():
    m=Market();f=market(m)
    ag=[];phr=[];r4=[];yr=[]
    for h in HORIZONS:
        for old,period in [(False,"full"),(True,"old"),(False,"recent")]:
            guard()
            p=load(h,old)
            ag.extend(grid(m,p,f,period,h))
            phr.extend(phase_robust(m,p,f,period,h))
            if period!="recent":r4.extend(rolling(m,p,f,period,h))
            yr.extend(annual(m,p,f,period,h))
        print(h,len(ag),len(phr),len(r4),flush=True)
        load.cache_clear()
    for name,data in [("neighborhood",ag),("phase",phr),("rolling4",r4),("yearly",yr)]:
        pd.DataFrame(data).to_csv(OUT/f"{name}.csv",index=False)


if __name__=="__main__":
    main()
