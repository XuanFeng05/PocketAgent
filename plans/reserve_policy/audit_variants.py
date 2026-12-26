import numpy as np
import pandas as pd
from audit import independent
from study_policy import HERE,OUT,PREVIOUS,PANEL,load,inputs,dump,PERIODS


def main():
    names,ds,p=load(PANEL);_,market,core=inputs()
    raw=np.memmap(PREVIOUS/"raw_lifetime.bin",mode="r",dtype="<f8",shape=(len(ds),len(names)))
    modes=(0,3,4);checks=0;max_error=0.;trace=[]
    specs=[
        ("funding","announce","cash_lock50",0,.5,10,{}),("funding","persistent","pre_exit50",1,.5,10,dict(pre_exit=True)),
        ("funding","persistent","civil50",5,.5,10,{}),("funding","break20_10","plus50",6,.5,10,{}),
        ("reaction","exit_weak","defend",2,0,0,dict(defend=2)),("reaction","pause_all","defend",3,0,0,dict(defend=1)),
        ("extended","renew40","plus50",0,.5,40,dict(stop=True,market_exit=True,renew=True)),
        ("extended","market_floor","plus50",0,.5,20,dict(market_exit=True)),
        ("extended","drawdown10","plus50",1,.5,10,{}),("auction","preopen_cap","plus100",1,1.,10,dict(capped=True))]
    for stage in ("all","main"):
        a,b=PERIODS[stage];first=ds.searchsorted(a);last=ds.searchsorted(b,side="right")
        flags={f:pd.read_csv(OUT/f"{f}.txt",sep=" ").entry_flags.to_numpy(dtype=np.uint64) for f in set(r[0] for r in specs)}
        refs={f:pd.read_parquet(OUT/f"{f}_{stage}.parquet").set_index(["symbol","rule","account","mode"]) for f in flags}
        for name in ("002290.SZ","600036.SH","688599.SH","000587.SZ"):
            j=list(names).index(name)
            for model,rule,account,bit,weight,h,options in specs:
                for mode in modes:
                    opts=dict(options)
                    if "cash_lock" in account:opts["cash_lock"]=True
                    result,log=independent(p,raw,ds,market,core,(flags[model]&(1<<bit))>0,j,name,mode,first,last,account,weight,h,**opts)
                    ref=refs[model].loc[(name,rule,account,mode)]
                    err=max(abs(result[0]-ref.nav),abs(result[1]-ref.mdd));max_error=max(max_error,err)
                    assert err<1e-8 and result[2:5]==(ref.buys,ref.sells,ref.new_buys),(stage,name,model,rule,mode,result,ref.to_dict())
                    checks+=1
            for split in (.25,.5):
                for mode in (3,4):
                    pol=[];base=[];sig=(flags["funding"]&1)>0
                    independent(p,raw,ds,market,core,sig,j,name,mode,first,last,"alone",1.,10,capital=1e5*split,path=pol)
                    _,baselog=independent(p,raw,ds,market,core,sig&False,j,name,mode,first,last,"base",0,0,
                                          capital=1e5*(1-split),path=base)
                    curve=(np.array(pol)+np.array(base))/1e5
                    dd=(1-curve/np.maximum.accumulate(np.r_[1,curve])[1:]).max()
                    r=refs["funding"].loc[(name,"announce","split"+str(int(split*100)),mode)]
                    err=max(abs(dd-r.mdd),abs(curve[-1]-r.nav));max_error=max(max_error,err);assert err<1e-8
                    checks+=1
            if stage=="main" and name=="002290.SZ":
                for rule,sig,w in [("core",np.zeros(len(ds),bool),0),("announce50",(flags["funding"]&1)>0,.5),
                                    ("persistent50",(flags["funding"]&2)>0,.5)]:
                    result,log=independent(p,raw,ds,market,core,sig,j,name,3,first,last,"shared",w,10)
                    trace.extend(dict(rule=rule,**r) for r in log)
    pd.DataFrame(trace).to_csv(OUT/"focus_orders.csv",index=False,encoding="utf-8-sig")
    focus=pd.DataFrame(trace);focus[focus.entry.between("2024-09-20","2024-10-10")].to_csv(HERE/"holiday_conflict.csv",index=False,encoding="utf-8-sig")
    dump(HERE/"variant_checks.json",dict(independent_accounts=checks,max_error=max_error));print(checks,max_error)


if __name__=="__main__":main()
