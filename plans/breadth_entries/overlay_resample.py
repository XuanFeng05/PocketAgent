"""Joint robustness of sentiment gates as skips vs re-checking the market.

Whole tickers are sampled with replacement, whole market days in circular blocks.
The original, already observable trailing indicators travel with their dates.
Unfilled and repressed opportunities are cash. No optimization over gates.
"""
import sys,time
from session_limits import guard
from archive import Market,OUT,np,pd
from internal_transfer import rules
from joint import Sim,ERAS,H,blocks,schedule

FOLDER=OUT/"gate_boot"
BATCH=32
OPTIONS=("base","stress","newlow","joint","with_newlow","with_deep","triple","adl","decline",
         "recover","repeat","sma","close25","run5","wide")
VALID=("cash","edge","win","hit","dd","tail","market","gain","minret","maxdd")


def gate_flags(sim,w):
    x=rules(sim.m,w)
    b=sim.source
    n=(b[:,0,:]@w)
    breadth=(b[:,1,:]@w)/np.maximum(n,1)
    x["wide"]=breadth>=.30
    good=np.load(FOLDER/"strength.npy",mmap_mode="r")
    x["close25"]=x["base"]&((good@w)*4>=n)
    y=x["base"].copy()
    y[:4]=False
    for j in range(1,5):y[j:]&=x["base"][:-j]
    x["run5"]=y
    return {k:x[k] for k in OPTIONS}


def portfolio(sim,t,w):
    available,ids,normal,_,_,_,_,market_path,path=sim.inputs(t)
    x=w[:,ids]*normal
    count=x.sum(1,dtype=int)
    k=(count+4)//5
    start=k[:,None]-np.cumsum(x,axis=1,dtype=np.int32)+x
    weights=np.minimum(np.maximum(start,0),x).astype(float)
    value=weights@path/np.maximum(1,k[:,None])
    series=value[:,:H]
    peak=np.maximum(1.,np.maximum.accumulate(1.+series,axis=1))
    dd=(1.-(1.+series)/peak).max(1)
    ret=series[:,-1]
    hit=ret>0
    u=w[:,available].astype(float)
    market=(u@market_path[:,H-1])/np.maximum(1,u.sum(1))
    parent=x.astype(float)@path[:,H-1]/np.maximum(1,count)
    return np.column_stack([ret,ret-market,value[:,H],hit,dd,dd>.15,market,ret-parent,ret,dd])


def batch(sim,number,n,length,verify=False):
    rng=np.random.default_rng([20261225,number,length])
    total=len(sim.m.names)
    w=np.ones((1,total),dtype="i2") if verify else rng.multinomial(total,np.full(total,1/total),size=n).astype("i2")
    checks=gate_flags(sim,w.T.astype("f4"))
    summary=np.zeros((n,len(ERAS),2,len(OPTIONS),len(VALID)))
    summary[:,:,:,:,8]=np.inf
    count=np.zeros(summary.shape[:-1],dtype="i4")
    # Only keep dates that appeared, so empty calendars don't affect the result.
    tasks={}
    for ix,(left,right) in enumerate(sim.bounds):
        ids=blocks(rng,n,left,right,length)
        first=schedule(ids,checks["base"])
        for ki,key in enumerate(OPTIONS):
            scenario=checks[key]
            for method,cnt in enumerate([schedule(ids,scenario),first*scenario]):
                count[:,ix,method,ki]=cnt.sum(0)
                day,col=np.nonzero(cnt)
                for t,j,wt in zip(day.tolist(),col.tolist(),cnt[day,col].tolist()):
                    tasks.setdefault(t,[]).append((j,ix,method,ki,wt))
    for t,assign in tasks.items():
        v=np.array(assign,dtype=np.int32)
        used,inv=np.unique(v[:,0],return_inverse=True)
        sq=portfolio(sim,t,w[used])[inv]
        loc=tuple(v[:,:4].T)
        # Each entry unique within a date: cnt includes the multiplicity on the trajectory.
        r=summary[loc]
        r[:,:8]+=sq[:,:8]*v[:,4:5]
        r[:,8]=np.minimum(r[:,8],sq[:,8])
        r[:,9]=np.maximum(r[:,9],sq[:,9])
        summary[loc]=r
    summary[:,:,:,:,:8]/=np.maximum(1,count[...,None])
    summary[count==0]=np.nan
    return count,summary


def prepare(sim):
    FOLDER.mkdir(exist_ok=True,parents=True)
    path=FOLDER/"strength.npy"
    if not path.exists():
        fill=np.lib.format.open_memmap(path,mode="w+",dtype="f4",shape=sim.m.bar.shape)
        for i,row in enumerate(sim.m.bar):
            if i%100==0:guard()
            fill[i]=(row["valid"]>0)&(2*row["c"]>=row["h"]+row["l"])
        fill.flush()
    counts,out=batch(sim,0,1,0,True)
    ref=pd.read_csv(OUT/"risk.csv")
    for k,era in enumerate(ERAS):
        one=ref[(ref.period==era)&(ref.gate=="dual")&(ref.group=="discount_q")&(ref.h==20)].iloc[0]
        assert np.isclose(out[0,k,0,0,0],one.carry)
        assert abs(out[0,k,0,0,9]-one.max_dd)<1e-8
        assert one.events==counts[0,k,0,0]
    debug=[]
    for k,era in enumerate(ERAS):
        for j,rule in enumerate(OPTIONS):
            for idx,label in enumerate(["self","fixed"]):
                x=out[0,k,idx,j]
                debug.append(dict(era=era,rule=rule,method=label,n=counts[0,k,idx,j],**dict(zip(VALID,x))))
    pd.DataFrame(debug).to_csv(OUT/"overlay_full.csv",index=False)
    print("checked",flush=True)


def write_summary():
    rows=[]
    for length in [120,60,240]:
        files=sorted(FOLDER.glob(f"{length}-*.npz"))
        if not files:continue
        nc=[];out=[]
        for f in files:
            with np.load(f) as data:
                nc.append(data["count"]);out.append(data["scores"])
        c=np.concatenate(nc);v=np.concatenate(out)
        for k,p in enumerate(ERAS):
            base=v[:,k,0,0]
            nbase=c[:,k,0,0]
            for method,label in enumerate(["self","fixed"]):
                for j,key in enumerate(OPTIONS):
                    values=v[:,k,method,j]
                    n=c[:,k,method,j]
                    d=values[:,0]-base[:,0]
                    slots=np.nan_to_num(values[:,0])*n/np.maximum(1,nbase)-base[:,0]
                    diff=values[:,1]-base[:,1]
                    dd=values[:,9]-base[:,9]
                    def emit(metric,x):
                        finite=x[np.isfinite(x)]
                        if not len(finite):return
                        low,med,high=np.quantile(finite,[.025,.5,.975])
                        rows.append(dict(period=p,method=label,rule=key,block=length,draws=len(n),
                            valid=len(finite),metric=metric,avg=finite.mean(),low=low,median=med,high=high,
                            positive=(finite>1e-9).mean()))
                    for metric,arr in [("windows",n),("conditional_delta",d),("total_normalized_delta",slots),
                           ("alpha_delta",diff),("risk_delta",dd)]:emit(metric,arr)
                    for col,name in enumerate(VALID):emit(name,values[:,col])
    pd.DataFrame(rows).to_csv(OUT/"overlay_resample.csv",index=False)


def main():
    if "--summarize" in sys.argv:return write_summary()
    sim=Sim()
    prepare(sim)
    for size,count in [(120,10000),(60,5000),(240,5000)]:
        tick=time.monotonic()
        for number in range(0,count,BATCH):
            guard()
            file=FOLDER/f"{size}-{number:06d}.npz"
            if "--resume" in sys.argv and file.exists():continue
            n=min(BATCH,count-number)
            c,v=batch(sim,number,n,size)
            np.savez(file,count=c,scores=v)
            if number%320==0 or number+n==count:print(size,number+n,count,round(time.monotonic()-tick,1),flush=True)
            if number in [0,1984,4960] and number>0:write_summary()
        write_summary()


if __name__=="__main__":main()
