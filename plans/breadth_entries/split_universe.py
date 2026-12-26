"""Out-of-universe checks. Measure breadth on one fixed ticker set and buy only in the complement.

Random partitions address sensitivity to archive membership, NOT additional independent history.
"""
from archive import np,pd,OUT,Market,HORIZONS,COST,bit
from engine import dates,screen,executable
from market import market
from session_limits import guard
from pathlib import Path
import sys,time

N_SPLIT=2000
MASKS=("b20","dual","two","three","five")
STORE=OUT/"split_cache"


def prepare(m):
    STORE.mkdir(parents=True,exist_ok=True)
    mat=np.lib.format.open_memmap(STORE/"breadth.npy",mode="w+",dtype="f4",
                    shape=(m.end,3,len(m.names)))
    rank=np.lib.format.open_memmap(STORE/"order.npy",mode="w+",dtype="i2",
                    shape=(m.end,len(m.names)))
    carry=np.lib.format.open_memmap(STORE/"carry.npy",mode="w+",dtype="f4",
                    shape=(m.end,len(HORIZONS),len(m.names)))
    # Ascending close/EMA26 pre-sorted using only the signal-day data.
    for t in range(m.end):
        if t%100==0:guard()
        a=m.bar[t]
        mat[t,0]=a["valid"]
        mat[t,1]=bit(a,22)
        mat[t,2]=bit(a,30)
        cond=screen(a,"ordinary")
        ids=np.flatnonzero(cond)
        rank[t]=-1
        rank[t,:len(ids)]=ids[np.argsort(a["d"][ids],kind="stable")]
    mat.flush();rank.flush()
    del mat,rank
    # Build marks in reverse order. Track the next 60 observations without
    # using a quote beyond the assigned terminal day.
    count=len(m.names)
    for lo in range(0,m.end,96):
        guard()
        hi=min(m.end,lo+96)
        upto=min(m.end,hi+max(HORIZONS))
        sub=m.bar[lo:upto]
        close=sub["c"].copy()
        blocked=np.cumsum(sub["blocked"],axis=0)
        for q in range(1,len(close)):
            close[q]=np.where(close[q]>0,close[q],close[q-1])
        for t in range(lo,hi):
            if t+1>=m.end:continue
            can=executable(m,t+1)&(m.bar[t]["valid"]>0)
            op=m.bar[t+1]["o"]
            q=t-lo
            for k,h in enumerate(HORIZONS):
                if t+h>=m.end:continue
                active=can&(blocked[q+h]==blocked[q])
                p=np.divide(close[q+h],op,out=np.zeros(count),where=active)
                carry[t,k]=np.where(can,p*COST-1.,0.)
    carry.flush()
    print("technical archive and liquidation marks built",flush=True)


def pick_dates(mask,lo,hi,h):
    avail=lo
    result=[]
    for t in np.flatnonzero(mask[lo:hi-h])+lo:
        if t>=avail:
            result.append(t)
            avail=t+h
    return result


def select(operand):
    v,b,a=operand.T
    b20=(v>=20)&(5*b>=v)
    joint=b20&(10*a>=v)
    count=np.zeros(len(v),dtype=int)
    y=np.flatnonzero(joint)
    if len(y):
        starts=np.r_[0,np.flatnonzero(np.diff(y)>1)+1]
        count[y]=np.arange(len(y))-np.repeat(starts,np.diff(np.r_[starts,len(y)]))+1
    return b20,joint,count>=2,count>=3,count>=5


def summarize_part(payload,nb,names,scores,h,k,states):
    rows=[]
    for (era,clock),ix in states.items():
        n=len(ix)
        if not n:continue
        values=np.asarray([payload[t] for t in ix])
        z=values[values[:,0]>0]
        if len(z):
            ret,ctl,raw,win,rate=z[:,1:].mean(axis=0)
        else:ret=ctl=raw=win=rate=np.nan
        rows.append(dict(period=era,gate=clock,h=h,run=nb,ref=names,events=n,filled=len(z),
            average=float(values[:,0].mean()),ret=ret,market=ctl,edge=ret-ctl,
            parent=raw,vs_parent=ret-raw,wins=win,random_wins=rate,
            overall=np.nansum(values[:,1])/n,ratio=len(z)/n,
            worst=np.nanmin(values[:,1]) if len(z) else np.nan))
    return rows


def run_batch(m,ref,target,labels,indices,hs,source,order,returns):
    """A split is fixed across all dates. No current membership list is used."""
    ns=ref.shape[1]
    obs=(source.reshape(-1,source.shape[-1])@ref.astype("f4")).reshape(m.end,3,ns)
    result=[]
    regions={era:dates(m,era) for era in ("old","full","recent")}
    for r in range(ns):
        guard()
        available=target[:,r]
        triggers=select(obs[:,:,r])
        for k,h in enumerate(HORIZONS):
            if h not in hs:continue
            states={}
            for period,(lo,hi) in regions.items():
                for name,mask in zip(MASKS,triggers):
                    states[(period,name)]=pick_dates(mask,lo,hi,h)
            union=set().union(*states.values())
            out={}
            for t in union:
                z=order[t]
                z=z[z>=0]
                pool=z[available[z]]
                if not len(pool):
                    out[t]=(0,np.nan,np.nan,np.nan,np.nan,np.nan)
                    continue
                subset=pool[:(len(pool)+4)//5]
                day=returns[t,k]
                benchmark=day[available&(source[t,0]>0)]
                q=day[subset]
                if not len(benchmark):raise ValueError("empty benchmark")
                out[t]=(len(q),q.mean(dtype=float),benchmark.mean(dtype=float),
                        day[pool].mean(dtype=float),(q>0).mean(),(benchmark>0).mean())
            result+=summarize_part(out,indices[r],labels[r],None,h,k,states)
    return result


def check(m,source,order,returns):
    rows=[]
    for past in ["","past_"]:
        p=pd.read_parquet(OUT/(past+"windows.parquet"))
        p=p[(p.gate=="dual")&(p.group=="discount_q")]
        for r in p.itertuples():
            z=order[r.t]
            a=z[z>=0]
            q=a[:(len(a)+4)//5]
            assert len(q)==r.n
            val=returns[r.t,HORIZONS.index(r.h),q].mean(dtype=float) if len(q) else 0
            assert abs(r.carry-val)<1e-6
    print("cross-checked ordinary event counts and carry marks",flush=True)


def exchange(m,source,order,returns):
    sh=np.char.endswith(m.names,".SH")
    sz=~sh
    main=m.board==0
    gem=m.board==1
    both=np.ones(len(m.names),bool)
    b=[("SH_to_SZ",sh,sz),("SZ_to_SH",sz,sh),("main_to_growth",main,~main),
       ("growth_to_main",~main,main),("SH_to_SH",sh,sh),("SZ_to_SZ",sz,sz),
       ("all_to_main",both,main),("all_to_chinext",both,gem),("all_to_star",both,m.star),
       ("all",both,both)]
    ref=np.stack([v for _,v,_ in b],axis=1)
    other=np.stack([v for _,_,v in b],axis=1)
    result=run_batch(m,ref,other,[k for k,_,_ in b],list(range(len(b))),HORIZONS,
                     source,order,returns)
    pd.DataFrame(result).to_csv(OUT/"exchange.csv",index=False)


def main():
    m=Market()
    if "--build" in sys.argv:prepare(m)
    source,order,returns=[np.load(STORE/(x+".npy"),mmap_mode="r") for x in ["breadth","order","carry"]]
    check(m,source,order,returns)
    exchange(m,source,order,returns)
    results=[]
    limit=16 if "--pilot" in sys.argv else N_SPLIT
    hs=HORIZONS
    for rate in (50,20,10):
        label=f"{rate}pct"
        start=time.monotonic()
        for b in range(0,limit,16):
            guard()
            path=STORE/f"{rate}-{b}.parquet"
            if path.exists() and "--resume" in sys.argv:
                results.append(pd.read_parquet(path))
                continue
            rng=np.random.default_rng([41260,rate,b])
            size=min(16,limit-b)
            ref=rng.random((len(m.names),size))<rate/100
            rows=run_batch(m,ref,~ref,[label]*size,list(range(b,b+size)),hs,source,order,returns)
            frame=pd.DataFrame(rows)
            results.append(frame)
            frame.to_parquet(path,index=False)
            if b%160==0 or b+16>=limit:
                print(rate,b+16,limit,round(time.monotonic()-start,1),flush=True)
    d=pd.concat(results,ignore_index=True)
    by=d.groupby(["period","ref","gate","h"])
    result=by.mean(numeric_only=True)
    result["count"]=by.size()
    for key in ("edge","vs_parent","ret","wins","events"):
        result[key+"_low"]=by[key].quantile(.05)
        result[key+"_high"]=by[key].quantile(.95)
    result["positive"]=by.edge.apply(lambda x:(x>0).mean())
    result["better"]=by.vs_parent.apply(lambda x:(x>0).mean())
    name="pilot" if limit==16 else "split"
    result.reset_index().to_csv(OUT/(name+".csv"),index=False)
    d.to_parquet(OUT/(name+".parquet"),index=False)


if __name__=="__main__":main()
