"""Across both time and ticker IDs: compare a fixed rule with historical re-selection.

Holdout stocks never enter the trigger breadth calculation. Keep all split paths,
including poor or empty results. Each market window is one observation.
"""
import sys
import time
from archive import np,pd,OUT,Market,bit
from engine import screen
from risk import horizon,drawdown
from session_limits import guard

FOLDER=OUT/"transfer"
N=2000
BATCH=16
H=20
GATES=["b20","b30","atr","dual","run2","run3","stable","rsi"]
NAMES=["normal","discount","fall20","fall5","atr","strength","quiet","rsi",
       "blend","shallow","deep10","deep30","deep20names"]
COLS=["ret","edge","dd","wins","profitable","tail","traded","size","worst","max_dd"]
PERIODS=[("old","1997-01-01","2011-01-01"),("early","2011-01-01","2019-01-01"),
         ("middle","2019-01-01","2022-01-01"),("late","2022-01-01","2026-11-28")]


def bands(m):
    return [(m.index(a),m.index(b)) for _,a,b in PERIODS]


def count_inputs(m):
    out=np.lib.format.open_memmap(FOLDER/"other.npy",mode="w+",shape=(m.end,2,len(m.names)),dtype="f4")
    for t in range(m.end):
        if not t%100:guard()
        a=m.bar[t]
        out[t,0]=(a["valid"]>0)&(a["rsi"]<30)
        out[t,1]=(a["valid"]>0)&(2*a["c"]>=a["h"]+a["l"])
    out.flush()


def record_clocks(m):
    """For each fixed split store market gates selected from the reference half only."""
    source=np.load(OUT/"split_cache"/"breadth.npy",mmap_mode="r")
    if not (FOLDER/"other.npy").exists() or "--resume" not in sys.argv:count_inputs(m)
    extra=np.load(FOLDER/"other.npy",mmap_mode="r")
    s0=time.monotonic()
    union=np.zeros(m.end,bool)
    for start in range(0,N,BATCH):
        guard()
        file=FOLDER/f"calendar{start:04d}.npz"
        if "--resume" in sys.argv and file.exists():
            with np.load(file) as ar:union|=(ar["schedule"]>0).any(axis=1)
            continue
        size=min(BATCH,N-start)
        division=np.random.default_rng([41199,start]).random((len(m.names),size))<.50
        typed=division.astype("f4")
        v,b,a=(source.reshape(-1,len(m.names))@typed).reshape(m.end,3,size).transpose(1,0,2)
        r,s=(extra.reshape(-1,len(m.names))@typed).reshape(m.end,2,size).transpose(1,0,2)
        both=(5*b>=v)&(10*a>=v)
        yesterday=np.roll(both,1,axis=0)
        tests=(5*b>=v,10*b>=3*v,10*a>=v,both,both&yesterday,both&yesterday&np.roll(both,2,axis=0),
               both&(4*s>=v),5*r>=v)
        schedule=np.zeros((m.end,size),dtype="u1")
        for gate,mask in enumerate(tests):
            for lo,hi in bands(m):
                # A signal must have a fully matured observation before crossing the boundary.
                for q in range(size):
                    ready=lo
                    for t in np.flatnonzero(mask[lo:hi-H,q])+lo:
                        if t>=ready:
                            schedule[t,q]|=1<<gate
                            ready=t+H
        union|=(schedule>0).any(axis=1)
        np.savez(file,division=division,schedule=schedule)
        if not start%320:print("clocks",start,round(time.monotonic()-s0),flush=True)
    np.save(FOLDER/"dates.npy",np.flatnonzero(union))


def prepare_day(m,t):
    a=m.bar[t]
    pool=screen(a,"ordinary")
    i=np.flatnonzero(pool)
    p=a[i]
    vals=[-p["d"],-p["r20"],-p["r5"],-p["z"],
          (1+p["r60"])/np.maximum(.0001,1+p["r5"])-1,-p["vol"],-p["rsi"]]
    priority=np.stack([np.argsort(-x,kind="stable") for x in vals])
    curve,_,_=horizon(m,t,H)
    return (np.flatnonzero(a["valid"]),i,priority,curve[:,i].T.copy(),curve[-1].copy())


def portfolio_batch(day,division):
    """Calculate causal membership separately for each split before taking realized marks."""
    market,idx,priority,paths,all_return=day
    k=division.shape[1]
    result=np.zeros((k,len(NAMES),8))
    # Return if idle = zero, compare with the same held-out universe even on no-candidate dates.
    members=division[market].astype(float)
    random=(all_return[market]@members)/np.maximum(members.sum(0),1)
    result[:,:,1]=-random[:,None]
    if not len(idx):return result
    inpool=division[idx]
    sums=inpool.sum(0)
    active=sums>0
    if not active.any():return result
    ranks=np.zeros((len(priority),len(idx),k),dtype=np.int32)
    for j,v in enumerate(priority):
        ranks[j,v]=np.cumsum(inpool[v],axis=0,dtype=np.int32)
    mix=ranks[0]+ranks[3]
    order=np.argsort(mix,axis=0,kind="stable")
    blend=np.empty((len(idx),k),dtype=np.int32)
    np.put_along_axis(blend,order,np.cumsum(np.take_along_axis(inpool,order,axis=0),
                                        axis=0,dtype=np.int32),axis=0)
    q=(sums+4)//5
    filters=[inpool]+[inpool&(z<=q) for z in ranks]+[
        inpool&(blend<=q),inpool&(ranks[0]>sums-q),inpool&(ranks[0]<=(sums+9)//10),
        inpool&(ranks[0]<=(3*sums+9)//10),inpool&(ranks[0]<=20)]
    mask=np.stack(filters,axis=-1).reshape(len(idx),-1).T.astype(float)
    n=mask.sum(1)
    daily=mask@paths/np.maximum(1.,n[:,None])
    result[:,:,0]=daily[:,-1].reshape(k,-1)
    result[:,:,1]+=result[:,:,0]
    result[:,:,2]=drawdown(daily+1.,axis=1).reshape(k,-1)
    result[:,:,3]=((mask@(paths[:,-1]>0))/np.maximum(n,1)).reshape(k,-1)
    result[:,:,4]=result[:,:,0]>0
    result[:,:,5]=result[:,:,2]>.15
    result[:,:,6]=active[:,None]
    result[:,:,7]=n.reshape(k,-1)
    return result


def outcomes(m):
    days=np.load(FOLDER/"dates.npy")
    cache={}
    for i,t in enumerate(days):
        if i%64==0:guard()
        cache[t]=prepare_day(m,t)
    print("independent dates",len(cache),flush=True)
    tic=time.monotonic()
    groups=bands(m)
    for start in range(0,N,BATCH):
        guard()
        file=FOLDER/f"returns{start:04d}.npz"
        if "--resume" in sys.argv and file.is_file():continue
        with np.load(FOLDER/f"calendar{start:04d}.npz") as z:
            who=z["division"];clock=z["schedule"]
        k=who.shape[1]
        cnt=np.zeros((k,4,2,len(GATES)),int)
        stats=np.zeros((k,4,2,len(GATES),len(NAMES),len(COLS)))
        for ix,(lo,hi) in enumerate(groups):
            for j in np.flatnonzero((clock[lo:hi-H]>0).any(1))+lo:
                col=np.flatnonzero(clock[j])
                which=(clock[j,col,None]&(1<<np.arange(len(GATES))))>0
                for role in ([0] if ix==0 else [1] if ix==3 else [0,1]):
                    select=who[:,col] if role==0 else ~who[:,col]
                    out=portfolio_batch(cache[j],select)
                    for gi in np.flatnonzero(which.any(0)):
                        z=col[which[:,gi]];vals=out[which[:,gi]]
                        stats[z,ix,role,gi,:,:8]+=vals
                        stats[z,ix,role,gi,:,8]=np.minimum(vals[:,:,0],stats[z,ix,role,gi,:,8])
                        stats[z,ix,role,gi,:,9]=np.maximum(vals[:,:,2],stats[z,ix,role,gi,:,9])
                        cnt[z,ix,role,gi]+=1
        np.savez(file,stats=stats,cnt=cnt)
        if not start%80:print("weights",start+k,round(time.monotonic()-tic,1),flush=True)

def score():
    rows=[]
    for start in range(0,N,BATCH):
        guard()
        with np.load(FOLDER/f"returns{start:04d}.npz") as z:
            d=z["stats"];counts=z["cnt"]
        def join(mask,role):
            a=d[:,mask,role]
            k=counts[:,mask,role].sum(axis=1)
            data=a.sum(1)
            data[:,:,:,0:8]/=np.maximum(k[:,:,None,None],1)
            data[:,:,:,8]=a[:,:,:,:,8].min(1)
            data[:,:,:,9]=a[:,:,:,:,9].max(1)
            return data,k
        for split,stamp in [(1,"2011"),(2,"2019"),(3,"2022")]:
            train,na=join(slice(0,split),0)
            test,nb=join(slice(split,None),1)
            active=(na[:,:,None]>=15)&(train[:,:,:,6]>=.8)
            def arg(x):
                value=np.where(active,x,-np.inf)
                return np.unravel_index(np.argmax(value.reshape(len(d),-1),axis=1),value.shape[1:])
            selections=dict(best=arg(train[:,:,:,0]),best_edge=arg(train[:,:,:,1]),
                balanced=arg(train[:,:,:,0]-.5*train[:,:,:,2]))
            for key,g,n in [("locked","dual","discount"),("simple","b20","normal"),("parent","dual","normal"),
                       ("lighter","dual","deep30"),("loss20","dual","fall20"),("tight","dual","deep10"),
                       ("strong","dual","strength"),("persistent","run3","discount")]:
                selections[key]=(np.full(len(d),GATES.index(g)),np.full(len(d),NAMES.index(n)))
            for label,(g,n) in selections.items():
                for i in range(len(d)):
                    ai=train[i,g[i],n[i]];bi=test[i,g[i],n[i]]
                    metrics={k:v for k,v in zip(COLS,bi)}
                    rows.append(dict(run=start+i,split=stamp,method=label,gate=GATES[g[i]],
                         rule=NAMES[n[i]],ntrain=na[i,g[i]],ntest=nb[i,g[i]],
                         train=ai[0],train_edge=ai[1],optimism=ai[0]-bi[0],
                         vs_locked=bi[0]-test[i,3,1,0],vs_parent=bi[0]-test[i,3,0,0],**metrics))
    frame=pd.DataFrame(rows)
    frame.to_parquet(OUT/"transfer_cases.parquet",index=False)
    grp=frame.groupby(["split","method"])
    summary=grp.mean(numeric_only=True)
    summary["draws"]=grp.size()
    for k in ("ret","edge","dd","max_dd","vs_locked","vs_parent"):
        summary[k+"_low"]=grp[k].quantile(.05)
        summary[k+"_high"]=grp[k].quantile(.95)
    summary["beat"]=grp.edge.apply(lambda x:(x>0).mean())
    summary["better"]=grp.vs_locked.apply(lambda x:(x>0).mean())
    summary.reset_index().to_csv(OUT/"transfer.csv",index=False)
    freq=frame[frame.method.isin(["best","best_edge","balanced"])].groupby(["split","method","gate","rule"]).size()
    freq.rename("times").reset_index().to_csv(OUT/"winners.csv",index=False)
    print("complete",len(frame),flush=True)


def main():
    FOLDER.mkdir(exist_ok=True)
    m=Market()
    record_clocks(m)
    outcomes(m)
    score()


if __name__=="__main__":main()
