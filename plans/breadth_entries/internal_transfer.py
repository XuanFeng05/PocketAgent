"""Cross-ticker validation of internally reconstructed sentiment overlays.

The advancing/declining, near-limit, moving average and 250-day extremes are
computed ONLY on the reference tickers, and all forward marks on the other tickers.
"""
from session_limits import guard
from archive import np,pd,Market,OUT,HORIZONS
from engine import dates
from resilience import spacing
from pathlib import Path
import time,sys

N=2000
WIDTH=32
H=20
FOLDER=OUT/"internal_folds"


def rolling_counts(m,ref):
    raw=np.load(OUT/"internal_components.npy",mmap_mode="r")
    # Split time into chunks to avoid materializing a full float market matrix.
    k=ref.shape[1]
    mat=np.empty((m.end,10,k),dtype=np.float32)
    for i in range(0,m.end,256):
        x=raw[i:i+256]
        mat[i:i+len(x)]=(x.reshape(-1,len(m.names)).astype(np.float32)@ref).reshape(len(x),10,k)
    return mat.transpose(1,0,2).astype(float)


def rules(m,ref,verify=False):
    inputs=np.load(OUT/"split_cache"/"breadth.npy",mmap_mode="r")
    v,b,a=(inputs.reshape(-1,len(m.names))@ref).reshape(m.end,3,-1).transpose(1,0,2)
    dual=(b*5>=v)&(a*10>=v)&(v>0)
    members,nh,nl,n20,above20,adv,dec,pairs,w5,heavy=rolling_counts(m,ref)
    net=100*(nh-nl)/np.maximum(members,1)
    pressure=heavy/np.maximum(pairs,1)
    advrate=adv/np.maximum(pairs,1)
    biggest=pd.DataFrame(pressure).shift().rolling(250).quantile(225/249,interpolation="nearest").to_numpy()
    lowest=pd.DataFrame(advrate).shift().rolling(250).quantile(24/249,interpolation="nearest").to_numpy()
    ice=(pressure>=biggest)&(advrate<=lowest)&(heavy>=1)
    adl=pd.DataFrame(np.cumsum(adv-dec,axis=0))
    adl_low=(adl<adl.shift().rolling(59).min()).to_numpy()
    lows=nl/np.maximum(members,1)
    shrinking=np.diff(lows,axis=0,prepend=np.zeros((1,ref.shape[1])))<0
    recent=pd.DataFrame(dual*1.).rolling(5).sum().fillna(0).to_numpy()
    if verify:
        original=pd.read_csv(OUT/"internals.csv")
        for arr,col in [(members,"members"),(nh,"nh"),(nl,"nl"),(adv,"adv"),(dec,"dec"),(heavy,"heavy")]:
            assert np.array_equal(arr[:,0],original[col])
        assert (ice[300:,0]==original.stress.to_numpy()[300:]).mean()>.999
    return {"base":dual,"stress":ice,"newlow":net<=-10,"newdeep":net<=-20,
            "union":ice|dual,"ice_only":ice&~dual,"dual_only":~ice&dual,"joint":ice&dual,
            "with_newlow":dual&(net<=-10),"with_deep":dual&(net<=-20),
            "triple":dual&(net<=-10)&ice,"adl":dual&~adl_low,
            "decline":dual&(w5>=.20*pairs),"recover":dual&shrinking,
            "sma":dual&(5*above20<=n20),"repeat":dual&(recent>=2),
            "newhigh":dual&~shrinking}


def evaluate(m,source,values,order,reference,start,verify=False):
    result=[]
    conditions=rules(m,reference.astype(np.float32),verify=verify)
    eras={"full":(m.cut,m.end),"old":(m.index("1998"),m.cut),
          "recent":(m.index("2022-11-28"),m.end)}
    for j in range(reference.shape[1]):
        guard()
        heldout=~reference[:,j] if not verify else reference[:,j]
        funds={}
        for label,(left,end) in eras.items():
            clock=spacing(np.flatnonzero(conditions["base"][:,j]),left,end,H)
            subsets={}
            for key,active in conditions.items():
                t=spacing(np.flatnonzero(active[:,j]),left,end,H)
                subsets["self",key]=t
                subsets["fixed",key]=clock[active[clock,j]]
            marked=set().union(*subsets.values())
            for t in marked:
                if t in funds:continue
                r=values[t,HORIZONS.index(H)]
                eligible=heldout&(source[t,0]>0)
                ref=r[eligible]
                idx=order[t];idx=idx[idx>=0];idx=idx[heldout[idx]]
                k=(len(idx)+4)//5
                own=r[idx[:k]]
                back=ref.mean(dtype=float)
                mean=own.mean(dtype=float) if k else 0.
                funds[t]=(mean,back,mean-back,(own>0).mean() if k else 0.,
                         float(k>0),float(mean>0),float(mean<-.1),k)
            baseline=np.asarray([funds[t] for t in clock])[:,0].mean()
            for (method,key),ts in subsets.items():
                n=len(clock) if method=="fixed" else len(ts)
                # A skipped fixed opportunity counts as cash. Missing cohort = zero on that event.
                if not n:continue
                if len(ts):
                    x=np.asarray([funds[t] for t in ts]);avg=x.mean(axis=0);worst=x[:,0].min()
                else:
                    avg=np.full(8,np.nan);worst=0.
                cash=avg[0]*len(ts)/n if len(ts) else 0.
                result.append(dict(period=label,split=j+start,method=method,rule=key,
                    total=n,events=len(ts),baseline=baseline,cash=cash,delta=cash-baseline,
                    active=avg[4],ret=avg[0],market=avg[1],edge=avg[2],win=avg[3],hit=avg[5],
                    loss10=avg[6],names=avg[7],worst=worst))
    return pd.DataFrame(result)


def main():
    m=Market()
    FOLDER.mkdir(exist_ok=True)
    source,order,values=[np.load(OUT/"split_cache"/(x+".npy"),mmap_mode="r")
                         for x in ("breadth","order","carry")]
    base=evaluate(m,source,values,order,np.ones((len(m.names),1),bool),-1,True)
    a=base[(base.period=="full")&(base.rule=="base")&(base.method=="self")].iloc[0]
    assert a.events==44 and abs(a.cash-.05833)<.0001
    base.to_csv(OUT/"internal_unsplit.csv",index=False)
    tic=time.monotonic()
    parts=[]
    trials=WIDTH if "--pilot" in sys.argv else N
    for first in range(0,trials,WIDTH):
        guard()
        cache=FOLDER/f"{first:04d}.parquet"
        if cache.is_file() and "--resume" in sys.argv:
            parts.append(pd.read_parquet(cache))
            continue
        n=min(WIDTH,trials-first)
        ref=np.random.default_rng([1280226,first]).random((len(m.names),n))<.50
        sample=evaluate(m,source,values,order,ref,first)
        sample.to_parquet(cache,index=False)
        parts.append(sample)
        if first%160==0 or first+n==trials:print(first+n,round(time.monotonic()-tic,1),flush=True)
    data=pd.concat(parts,ignore_index=True)
    by=data.groupby(["period","method","rule"])
    ans=by.mean(numeric_only=True)
    ans["trials"]=by.size()
    for col in ("edge","delta","cash"):
        ans["low_"+col]=by[col].quantile(.05)
        ans["high_"+col]=by[col].quantile(.95)
        ans["positive_"+col]=by[col].apply(lambda v:(v>1e-8).mean())
    ans.reset_index().to_csv(OUT/("internal_transfer.csv" if trials==N else "internal_pilot.csv"),index=False)


if __name__=="__main__":main()
