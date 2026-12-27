"""Two-way stress. Rebuild each rank threshold, signal calendar AND list with resampled tickers.

Independent of policy choice. Outputs sensitivity ranges, not additional empirical observations.
"""
from archive import OUT,np,pd,Market
from engine import dates,screen,tradable
from risk import horizon,drawdown
from session_limits import guard
import sys,time,math
from functools import lru_cache

CLOCKS=("dual","price_only","run5")
PORTS=("market","pool","discount_q","shallow","deep10","fall20","no_volume_check","strength20","without_minimum")
MEASURES=("ret","wins","dd","hit","dd15","low","size","active")
ERAS=("full","old","recent")
FOLDER=OUT/"joint"
H=20


def blocks(rng,k,left,right,length):
    n=right-left-H
    if not length:return np.broadcast_to(np.arange(left,right-H),(k,n))
    starts=rng.integers(n,size=(k,(n+length-1)//length),dtype="i4")
    return ((starts[:,:,None]+np.arange(length,dtype="i4"))%n).reshape(k,-1)[:,:n]+left


def schedule(index,flag):
    """Count repeated uses of each observed date for each bootstrapped market trajectory."""
    xx,yy=index.shape
    values=flag[index,np.arange(xx)[:,None]]
    table=np.where(values,np.arange(yy,dtype="i4"),np.int32(yy))
    table[:]=np.minimum.accumulate(table[:,::-1],axis=1)[:,::-1]
    cur=table[:,0].copy()
    out=np.zeros((len(flag),xx),dtype=np.int16)
    while True:
        keys=np.flatnonzero(cur<yy)
        if not len(keys):break
        pos=index[keys,cur[keys]]
        out[pos,keys]+=1
        cur[keys]+=H
        keys=keys[cur[keys]<yy]
        cur[keys]=table[keys,cur[keys]]
    return out


def partial_take(w,count,order=None):
    """Select the first count entries in an ordering with integer multiplicities."""
    x=w if order is None else w[:,order]
    remaining=count[:,None]-np.cumsum(x,axis=1,dtype=np.int32)+x
    z=np.minimum(np.maximum(0,remaining),x)
    if order is None:return z
    out=np.empty_like(z)
    out[:,order]=z
    return out


class Sim:
    def __init__(self):
        self.m=Market()
        self.source=np.load(OUT/"split_cache"/"breadth.npy",mmap_mode="r")
        self.bounds=[dates(self.m,k) for k in ERAS]

    @lru_cache(950)
    def inputs(self,t):
        # Per-date membership and all ranking keys predate the return path.
        a=self.m.bar[t]
        eligible=np.flatnonzero(a["valid"]>0)
        pool=screen(a,"ordinary")
        unrestricted=screen(a,"pass")
        novol=tradable(a)&screen(a,"dip")
        ids=np.flatnonzero(unrestricted|novol)
        ids=ids[np.argsort(a["d"][ids],kind="stable")]
        score=-(1+a["r60"][ids])/np.maximum(.0001,1+a["r5"][ids])
        vol_order=np.argsort(a["r20"][ids],kind="stable")
        strength_order=np.argsort(score,kind="stable")
        paths=horizon(self.m,t,H)[0]
        def marks(names):
            p=paths[:,names].T
            return np.ascontiguousarray(np.column_stack([p,p[:,-1]>0,np.ones(len(p))]))
        return eligible,ids,pool[ids],novol[ids],unrestricted[ids],vol_order,strength_order,marks(eligible),marks(ids)

    def evaluate(self,t,weights):
        available,ids,normal,novol,unrestricted,order,strength,market_path,path=self.inputs(t)
        idx=weights[:,ids]
        pool=idx*normal
        q=pool.sum(1,dtype=np.int32)
        n=(q+4)//5
        x=idx*novol;z=idx*unrestricted
        which=[pool,partial_take(pool,n),partial_take(pool[:,::-1],n)[:,::-1],
               partial_take(pool,(q+9)//10),partial_take(pool,n,order),
               partial_take(x,(x.sum(1,dtype=np.int32)+4)//5),partial_take(pool,np.minimum(q,20),strength),
               partial_take(z,(z.sum(1,dtype=np.int32)+4)//5)]
        assert len(which)+1==len(PORTS)
        v=np.empty((len(weights),len(PORTS),H+2))
        v[:,0]=weights[:,available].astype(float)@market_path
        if len(ids):
            mult=np.stack(which,axis=1)
            v[:,1:]=mult@path
        else:v[:,1:]=0.
        counts=v[:,:,-1]
        assert np.array_equal(counts[:,2],n)
        per=v[:,:,:-1]/np.maximum(counts[:,:,None],1.)
        paths=per[:,:,:H]
        ret=paths[:,:,-1]
        dd=drawdown(1+paths,axis=2)
        return np.stack([ret,per[:,:,-1],dd,ret>0,dd>.15,np.minimum(0,paths.min(2)),counts,counts>0],axis=2)

    def replicate(self,start,samples,length,exact=False):
        m=self.m
        rng=np.random.default_rng([1735,start,length])
        n=len(m.names)
        w=np.ones((1,n),np.int16) if exact else rng.multinomial(n,np.full(n,1/n),size=samples).astype(np.int16)
        v,b,a=(self.source.reshape(-1,n)@w.T.astype("f4")).reshape(m.end,3,samples).transpose(1,0,2)
        price=b*5>=v
        joint=price&(10*a>=v)
        run=joint.copy()
        for j in range(1,5):
            run[j:]&=joint[:-j]
            run[:j]=False
        weights=np.zeros((m.end,samples,len(ERAS),len(CLOCKS)),dtype=np.int16)
        for j,(lo,hi) in enumerate(self.bounds):
            index=blocks(rng,samples,lo,hi,length)
            for k,gate in enumerate((joint,price,run)):
                weights[:,:,j,k]=schedule(index,gate)
        nwin=weights.sum(0)
        shape=(*nwin.shape,len(PORTS))
        total=np.zeros((*shape,len(MEASURES)),float)
        worstdd=np.zeros(shape)
        minpnl=np.full(shape,np.inf)
        lowpath=np.zeros(shape)
        for t in np.flatnonzero(weights.any(axis=(1,2,3))):
            mask=weights[t].any(axis=(1,2))
            use=np.flatnonzero(mask)
            result=self.evaluate(int(t),w[use])
            indices,slice_id,key=np.nonzero(weights[t])
            rows=result[np.searchsorted(use,indices)]
            pos=(indices,slice_id,key)
            total[pos]+=weights[t][pos][:,None,None]*rows
            worstdd[pos]=np.maximum(worstdd[pos],rows[:,:,2])
            minpnl[pos]=np.minimum(minpnl[pos],rows[:,:,0])
            lowpath[pos]=np.minimum(lowpath[pos],rows[:,:,5])
        avg=total/np.maximum(nwin[:,:,:,None,None],1.)
        avg[nwin==0]=np.nan
        minpnl[nwin==0]=np.nan
        worstdd[nwin==0]=np.nan
        return dict(nwin=nwin,avg=avg,dd=worstdd,low=minpnl,dip=lowpath)

    def verify(self):
        raw=self.replicate(0,1,0,True)
        frame=pd.read_csv(OUT/"risk.csv")
        for period in ERAS:
            for key in ("dual","b20"):
                v=frame[(frame.h==20)&(frame.gate==key)&(frame.period==period)&(frame.group=="discount_q")].iloc[0]
                num=raw["nwin"][0,ERAS.index(period),int(key=="b20")]
                a=raw["avg"][0,ERAS.index(period),int(key=="b20"),2]
                assert num==v.events and abs(a[0]-v.carry)<1e-9 and abs(a[2]-v.dd)<1e-9,(period,key,num,v.events,a[0],v.carry)
        print("dual and simple clocks, price basis and paths reconciled",flush=True)


def summarize():
    out=[]
    for size in [120,60,240,480,0]:
        files=sorted(FOLDER.glob(f"{size}-*.npz"))
        if not files:continue
        chunks=[]
        for file in files:
            with np.load(file) as r:chunks.append({k:r[k] for k in r.files})
        q={k:np.concatenate([r[k] for r in chunks]) for k in chunks[0]}
        del chunks
        for i,p in enumerate(ERAS):
            for j,gate in enumerate(CLOCKS):
                v=q["avg"][:,i,j]
                perf=v[:,:,0]
                def emit(label,a):
                    x=a[np.isfinite(a)]
                    if not len(x):return
                    lo,mid,hi=np.quantile(x,[.025,.50,.975])
                    out.append(dict(era=p,clock=gate,block=size,metric=label,draws=len(a),valid=len(x),
                       avg=x.mean(),lo=lo,mid=mid,hi=hi,positive=(x>0).mean()))
                emit("events",q["nwin"][:,i,j])
                for k,key in enumerate(MEASURES):emit(key,v[:,2,k])
                for k,key in enumerate(PORTS):
                    if k==2:continue
                    emit("vs_"+key,perf[:,2]-perf[:,k])
                emit("worst_dd",q["dd"][:,i,j,2])
                emit("worst_ret",q["low"][:,i,j,2])
                emit("winner_gap",v[:,2,1]-v[:,0,1])
                if j:
                    emit("vs_dual",perf[:,2]-q["avg"][:,i,0,2,0])
    pd.DataFrame(out).to_csv(OUT/"joint.csv",index=False)


def main():
    FOLDER.mkdir(exist_ok=True)
    if "--summarize" in sys.argv:return summarize()
    sim=Sim()
    sim.verify()
    batch=32
    pilot="--pilot" in sys.argv
    for length,count in ([(120,96)] if pilot else [(120,20000),(60,5000),(240,5000),(480,5000),(0,2000)]):
        tic=time.monotonic()
        for start in range(0,count,batch):
            guard()
            fn=FOLDER/f"{length}-{start:06d}.npz"
            if "--resume" in sys.argv and fn.exists():continue
            x=sim.replicate(start,min(count-start,batch),length)
            np.savez(fn,**x)
            if start%640==0 or start+batch>=count:
                print(length,min(count,start+batch),count,round(time.monotonic()-tic,1),flush=True)
        summarize()


if __name__=="__main__":main()
