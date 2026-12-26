"""Separate cash/share ledger, with calendar bounds and source cross-checks."""
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import numpy as np
import pandas as pd
from study_policy import HERE,OUT,BASE,PRIOR,PREVIOUS,STAGED,R,PANEL,PERIODS,inputs,load,dump


def independent(p,raw,dates,cl,core,signals,j,name,mode,t0,t1,style,weight,horizon,stop=False,
                capital=100000.,cash_lock=False,market_exit=False,renew=False,capped=False,
                pre_exit=False,defend=0,path=None):
    f=np.column_stack([p[k][j] for k in ("open","high","low","close","volume","flags")])
    valid=f[:,4]>0;eligible=valid&(np.cumsum(valid)>=100)
    idx=np.flatnonzero(eligible&(np.arange(len(f))>=t0))
    anchor=idx[0] if len(idx) else len(f)
    cents=pd.Series(np.rint(100*raw[valid,j]*f[valid,3]/f[valid,0]),index=np.flatnonzero(valid))
    low=cents.reindex(range(len(f))).ffill().shift().le(100).to_numpy()
    forbid=cents.rolling(20,min_periods=1).min().reindex(range(len(f))).ffill().shift().le(100).to_numpy()
    fee=.002 if mode in (1,4) else .001;lots=mode>=3;minimum=2 if name.startswith("688") else 1
    cash=capital;qty=0.;peak=cash;mdd=0.;buys=sells=added=held=0
    role="";force=False;mark=0.;age=99999;prev=0.
    for t in np.flatnonzero(valid[:t0])[-1:]:mark=prev=f[t,3];age=t0-1-t
    ma=pd.Series(core["index"]).rolling(20,min_periods=1).mean().to_numpy()
    lev=core["index"].to_numpy();holiday=core.nat_pre_both.to_numpy();wash=cl.wash.to_numpy();rec=core.signals.to_numpy()&1;allocation=core.allocation.to_numpy()
    trace=[];live_cash=0.;off=0
    for t in range(t0,t1):
        op,hi,lo,close,v,flag=f[t];ok=v>0;had=qty>0
        h=holiday[t] if style!="alone" else 0
        pnc=style!="alone" and t>anchor and valid[t-1] and wash[t-1]
        rc=style!="alone" and t>anchor and valid[t-1] and rec[t-1]
        wants_old=h>0 or pnc or rc
        sig=t>anchor and valid[t-1] and signals[t]
        if defend and signals[t]:
            if h>0:h=0
            pnc=rc=sig=False;wants_old=False
            if had and defend==2:force=True
        flat=mode>=2 and ok and prev>0 and abs(hi-lo)<1e-9;up=flat and op>prev*1.047;down=flat and op<prev*.953
        px=None
        if had:
            off+=int(role=="policy" and wants_old)
            force|=bool(low[t] or (role=="holiday" and h==-1))
            if flag==2:px=0.
            elif ok:
                if force or op<=floor or op>=upper:
                    if not down:px=op
                    elif op<=floor:force=True
                elif lo<=floor:
                    if down:force=True
                    else:px=floor
                elif hi>=upper and not down:px=upper
            if px is None and role=="holiday" and h==-2:
                if ok and not down:px=close
                else:force=True
            if px is None and role=="policy" and pre_exit and t+1<len(dates) and holiday[t+1]>0:
                if ok and not down:px=close
                else:force=True
        if px is not None:
            gross=px*qty;cash+=gross-min(gross,max(5. if lots else 0.,gross*fee))
            trace.append(dict(symbol=name,kind=role,entry=str(dates[entered].date()),exit=str(dates[t].date()),net=(cash-live_cash)/spent))
            if role=="policy" and cash_lock:cash=live_cash
            qty=0.;force=False;sells+=1
        if not had and t>anchor and ok and not up and not forbid[t] and cash>1e-7 and (wants_old or sig):
            role="holiday" if h>0 else "panic" if pnc else "recovery" if rc else "policy"
            px=close if h==2 else op
            w={"holiday":1.,"panic":.5,"recovery":allocation[t],"policy":weight}[role]
            rp=raw[t,j]*(px/op)
            raw_cap=rp
            if role=="policy" and capped:raw_cap=int(cents.get(t-1,0)*102)//100/100.
            money=cash*w/(1+fee) if raw_cap>=rp-1e-8 and raw_cap>0 else 0.
            if lots:
                n=int(money/(100*raw_cap)) if raw_cap>0 else 0
                if n>0 and 100*n*raw_cap+max(5.,100*n*raw_cap*fee)>cash*w+1e-7:n-=1
                money=100*n*rp if n>=minimum else 0.
            elif money and capped and role=="policy":money*=rp/raw_cap
            if money>1e-8:
                live_cash=cash;spent=money+max(5. if lots else 0.,money*fee);cash-=spent;qty=money/px
                buys+=1;entered=t;added+=int(role=="policy");held=0;cost=px
                floor=.92*cost if role in ("panic","recovery") or (role=="policy" and stop) else -np.inf
                upper=1.06*cost if role=="panic" else np.inf;force=lo<=floor;marketfloor=min(lev[t-1],lev[t-2]);polfloor=lev[t-5]
        if qty and ok:
            held+=1
            if role=="policy" and held>=horizon:force=True
            if role=="policy" and renew and held==10 and not(close>cost and lev[t]>ma[t]):force=True
            if role=="panic" and held>=10:force=True
            if role=="recovery" and (held>=40 or (held==20 and not(close>cost and lev[t]>ma[t]))):force=True
        if qty and role=="recovery" and lev[t]<marketfloor:force=True
        if qty and role=="policy" and market_exit and lev[t]<polfloor:force=True
        if ok:prev=mark=close;age=0
        else:
            age+=1
            if flag==2:prev=mark=0.
        nav=cash+qty*(0. if mode>=2 and age>=60 else mark)
        if qty and role=="policy" and cash_lock:nav=live_cash
        if path is not None:path.append(nav)
        peak=max(peak,nav);mdd=max(mdd,1-nav/peak)
    return (max(0,nav/capital),mdd,buys,sells,added,off),trace


def crosscheck():
    # Use the previous study's standalone engine with the same complete-history panel.
    exe=R/"runtime_layer/tmp/stage_reclaim.exe";key="cls"
    names=pd.read_csv(STAGED/"cls_names.txt",header=None).iloc[:,0].tolist()
    assert "cluster126" in names
    with TemporaryDirectory(dir=OUT) as tmp:
        path=Path(tmp)
        for tag in ["main","early"]:
            a,b=PERIODS[tag]
            subprocess.run([str(exe),str(PANEL),str(PANEL/"market.txt"),str(PRIOR/"failure_lifetime.txt"),
                str(PREVIOUS/"raw_lifetime.bin"),a,b,str(path/"result"),str(path/"log"),"quick","none",str(STAGED/"history_lifetime.txt"),
                str(STAGED/"cls_lifetime.bin"),str(STAGED/"cls_names.txt"),"shared"],check=True)
            prior=pd.read_csv(path/"result",low_memory=False).query("rule=='cluster126'").set_index("symbol")
            new=pd.read_parquet(OUT/f"actual_{tag}.parquet",filters=[("rule","==","base"),("mode","==",3)]).set_index("symbol").loc[prior.index]
            for k in ["nav","mdd","buys","sells","quoted","ready"]:np.testing.assert_allclose(prior[k],new[k],atol=1e-10,rtol=1e-10)


def main():
    crosscheck()
    sy,ds,p=load(PANEL);dates,cl,core=inputs();assert ds.equals(dates)
    f=pd.read_csv(OUT/"actual.txt",sep=" ").entry_flags.to_numpy(np.uint64)
    raw=np.memmap(PREVIOUS/"raw_lifetime.bin",mode="r",dtype="<f8",shape=(len(ds),len(sy)))
    count=0;maximum=0;examples=[]
    for stage in ("early","main"):
        a,b=PERIODS[stage];start=ds.searchsorted(pd.Timestamp(a));end=ds.searchsorted(pd.Timestamp(b),side="right")
        stored=pd.read_parquet(OUT/f"actual_{stage}.parquet").set_index(["symbol","rule","account","mode"])
        for name in ("002290.SZ","600036.SH","000001.SZ","688599.SH","000587.SZ","600837.SH"):
            j=list(sy).index(name)
            for key,bit,days,stop in [("announce10",0,10,False),("announce1",0,1,False),("stop20",0,20,True),("effective10",1,10,False),("positive",3,10,False)]:
                for acct,w in [("alone",1.),("plus50",.5)]:
                    for mode in (0,3,4):
                        actual,tr=independent(p,raw,ds,cl,core,(f&(1<<bit))>0,j,name,mode,start,end,acct,w,days,stop)
                        row=stored.loc[(name,key,acct,mode)]
                        err=max(abs(actual[0]-row.nav),abs(actual[1]-row.mdd))
                        assert err<1e-8 and actual[2:]==(row.buys,row.sells,row.new_buys,row.old_blocked),(stage,name,key,acct,mode,actual,row.to_dict())
                        maximum=max(maximum,err);count+=1
                        if name=="002290.SZ" and key=="announce10" and mode==3 and stage=="main":
                            examples.extend(dict(account=acct,**r) for r in tr if r["kind"]=="policy")
    pd.DataFrame(examples).to_csv(HERE/"example_trades.csv",index=False,encoding="utf-8-sig")
    dump(HERE/"ledger_checks.json",dict(independent_accounts=count,max_error=maximum,prior_engine_full_cross_sections=2))
    print(count,maximum)


if __name__=="__main__":main()
