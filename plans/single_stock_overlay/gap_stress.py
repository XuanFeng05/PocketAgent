"""Independent share/cash/stopping ledger, explicit comparisons to fixed incumbent and lot costs."""
import numpy as np
import pandas as pd
from study import HERE,OUT,BASE,J,PERIODS,loadpan,dump
from gap import instructions
from old_data import HIST,load
from lot_test import source
from data import DATA


def environment(dates,folder):
    m=pd.read_csv(folder/"market.txt",sep=" ")
    guard=(pd.Series(1+m.ew_return).rolling(5).apply(np.prod,raw=True)<.95)|(m.wash.rolling(10,min_periods=1).max()>0)
    return guard.to_numpy()


def timeline(dates,signals,choice,guard,year=0,skip=None):
    prim=signals.spring.to_numpy();column=np.zeros(len(dates),int)
    for i in np.flatnonzero(prim==1):
        if i<2:continue
        alert=guard[i-2] if i>=2 else False
        pre=choice not in ("base","nat_only","both_only") and not (choice in ("guard","guard_spring") and alert)
        if dates[i].year==year or str(dates[i].date())==skip:pre=False
        if pre:column[i-1]=2
        else:column[i]=1
        if i+10<len(dates):column[i+10]=-1
    for holiday in ("national","may"):
        if choice in ("base","pre_only"):continue
        if holiday=="may" and choice not in ("both_only","both_pre"):continue
        hits=signals[holiday+"_gap"].to_numpy()
        for e in np.flatnonzero(hits==2):
            if e<1 or e+1>=len(dates):continue
            if choice=="guard" and guard[e-1]:continue
            if dates[e+1].year==year or str(dates[e+1].date())==skip:continue
            column[e]=2;column[e+1]=-1
    return column


def run_calendar(inputs,start,end,actions,mode,capital=100000.,trace=False):
    names,dates,p,raw,_,_,warm=inputs
    n=len(names);a=dates.searchsorted(pd.Timestamp(start));z=dates.searchsorted(pd.Timestamp(end),side="right")
    nav=np.ones((z-a,n),dtype=np.float32);cash=np.full(n,capital,dtype=float);q=np.zeros(n);last=np.zeros(n)
    age=np.full(n,99999);anchored=np.zeros(n,bool);pending=np.zeros(n,bool);orders=np.zeros(n,int);cost=0.002 if mode==1 else .001
    restricted=mode>=2;lots=mode==3
    minlots=np.where(np.char.startswith(np.array(names,dtype=str),"688"),2,1)
    enter_date=np.full(n,-1,int);spent=np.zeros(n);rows=[]
    def buy(mask,px,rawprice,t):
        idx=np.flatnonzero(mask)
        if not len(idx):return
        value=cash[idx]/(1+cost)
        if lots:
            lot=100*rawprice[idx];assert (lot>0).all()
            qty=np.floor(value/lot).astype(int)
            qty-=qty*lot+np.maximum(5.,qty*lot*cost)>cash[idx]+1e-7
            enough=qty>=minlots[idx];value=qty[enough]*lot[enough];idx=idx[enough]
        charge=np.maximum(5. if lots else 0.,value*cost);q[idx]=value/px[idx];cash[idx]-=value+charge;orders[idx]+=1
        spent[idx]=value+charge;enter_date[idx]=t
    for t in range(a,z):
        ok=p["volume"][:,t]>0;op=p["open"][:,t];cl=p["close"][:,t];flag=p["flags"][:,t]==2;signal=actions[t]
        flat=ok&restricted&(last>0)&(abs(p["high"][:,t]-p["low"][:,t])<1e-9)
        down=flat&(op<last*.953);up=flat&(op>last*1.047)
        if signal==-1:pending|=q>0
        sold=(q>0)&(flag|(ok&~down&pending))
        if sold.any():
            idx=np.flatnonzero(sold);value=q[idx]*np.where(flag[idx],0.,op[idx])
            charge=np.minimum(value,np.maximum(5. if lots else 0.,value*cost));cash[idx]+=value-charge
            if trace:rows.extend(zip(idx,enter_date[idx],np.full(len(idx),t),((value-charge)-spent[idx])/capital))
            q[idx]=0;pending[idx]=False;orders[idx]+=1
        if signal == -2:
            close_sale=(q>0)&ok&~down
            idx=np.flatnonzero(close_sale)
            if len(idx):
                value=q[idx]*cl[idx]
                charge=np.minimum(value,np.maximum(5. if lots else 0.,value*cost))
                cash[idx]+=value-charge
                if trace:rows.extend(zip(idx,enter_date[idx],np.full(len(idx),t),((value-charge)-spent[idx])/capital))
                q[idx]=0;pending[idx]=False;orders[idx]+=1
            pending|=q>0
        if signal in (1,2):
            px=op if signal==1 else cl
            rawprice=None
            if lots:
                with np.errstate(invalid="ignore",divide="ignore"):
                    rawprice=raw[:,t] if signal==1 else raw[:,t]*cl/op
            buy((q==0)&anchored&ok&~up&~sold&(cash>1e-8),px,rawprice,t)
        age=np.where(ok,0,age+1);last=np.where(ok,cl,np.where(flag,0,last));anchored|=ok&(warm<=t)
        val=np.where(restricted&(age>=60),0.,last);nav[t-a]=(cash+q*val)/capital
    if trace:
        idx=np.flatnonzero(q>0)
        if len(idx):rows.extend(zip(idx,enter_date[idx],np.full(len(idx),z-1),(q[idx]*val[idx]-spent[idx])/capital))
    assert cash.min()>-1e-5
    return nav,orders,rows


def panic_curve(inp,a,b,mode,capital):
    names,dates,p,raw,_,wash,warm=inp
    first=dates.searchsorted(pd.Timestamp(a));stop=dates.searchsorted(pd.Timestamp(b),side="right");n=len(names)
    nav=np.empty((stop-first,n),np.float32);cash=np.full(n,capital,dtype=float);units=np.zeros(n);entry=np.zeros(n)
    held=np.zeros(n,int);force=np.zeros(n,bool);ready=np.zeros(n,bool);age=np.full(n,9999);last=np.zeros(n)
    orders=np.zeros(n,int);rate=.002 if mode==1 else .001
    minlot=np.where(np.char.startswith(np.array(names,dtype=str),"688"),2,1)
    for t in range(first,stop):
        ok=p["volume"][:,t]>0;o=p["open"][:,t];h=p["high"][:,t];l=p["low"][:,t];flag=p["flags"][:,t]==2
        flat=(mode>=2)&ok&(last>0)&(abs(h-l)<1e-9);up=flat&(o>last*1.047);down=flat&(o<last*.953)
        was=units>0;sp=entry*.92;tp=entry*1.06
        gap=force|(o<=sp)|(o>=tp);loss=~gap&(l<=sp);profit=~gap&~loss&(h>=tp)
        sell=was&(flag|(ok&~down&(gap|loss|profit)))
        if sell.any():
            px=np.where(flag,0.,np.where(gap,o,np.where(loss,sp,tp)));value=units[sell]*px[sell]
            cash[sell]+=value-np.minimum(value,np.maximum(5. if mode==3 else 0.,value*rate));units[sell]=0;force[sell]=False;orders[sell]+=1
        force|=was&down&((o<=sp)|(l<=sp))
        enter=(~was)&ready&ok&~up&(p["volume"][:,t-1]>0)&bool(wash[t-1])&(cash>1e-8)
        if enter.any():
            idx=np.flatnonzero(enter);value=cash[idx]/(1+rate)
            if mode==3:
                lot=raw[idx,t]*100;qty=np.floor(value/lot).astype(int)
                qty-=qty*lot+np.maximum(5.,qty*lot*rate)>cash[idx]+1e-7
                yes=qty>=minlot[idx];idx=idx[yes];value=qty[yes]*lot[yes]
            units[idx]=value/o[idx];entry[idx]=o[idx];cash[idx]-=value+np.maximum(5. if mode==3 else 0.,value*rate);orders[idx]+=1;held[idx]=0;force[idx]=l[idx]<=o[idx]*.92
        held+=(units>0)&ok;force|=(units>0)&(held>=10)
        age=np.where(ok,0,age+1);last=np.where(ok,p["close"][:,t],np.where(flag,0,last));ready|=ok&(warm<=t)
        nav[t-first]=(cash+units*np.where((mode>=2)&(age>=60),0.,last))/capital
    return nav,orders


def source_for(tag):
    if tag!="lifetime":return source(tag if tag in ("old","reserved") else "recent")
    sy,dates,p=load(BASE/"lifetime");warm=np.full(len(sy),len(dates))
    for j in range(len(sy)):
        ix=np.flatnonzero(p["volume"][j]>0)
        if len(ix)>=100:warm[j]=ix[99]
    return sy,dates,p,None,None,pd.read_csv(BASE/"lifetime"/"market.txt",sep=" ").wash.to_numpy(),warm


def report(nav,base,mask,n,order,years):
    v=nav[:,mask];last=v[-1].astype(float);b=base[-1,mask];mdd=np.zeros(len(last));peak=np.ones(len(last))
    for row in v:peak=np.maximum(peak,row);mdd=np.maximum(mdd,1-row/peak)
    pos=last>1+1e-9;neg=last<1-1e-9;zero=order[mask]==0
    ann=last**(1/years)-1 if years else np.full(len(last),np.nan)
    return dict(n=len(last),positive=int(pos.sum()),negative=int(neg.sum()),zero=int(zero.sum()),positive_rate=pos.mean(),
                median=np.median(last)-1,median_cagr=np.median(ann) if years else None,median_mdd=np.median(mdd),q90_mdd=np.quantile(mdd,.9),
                worst=last.min()-1,q10=np.quantile(last,.1)-1,worst_dd=mdd.max(),goals=int((pos&(ann>.2)&(mdd<=.15)).sum()) if years else None,
                rescued=int(((b<1-1e-9)&pos).sum()),lost=int(((b>1+1e-9)&neg).sum()),median_orders=np.median(order[mask]))


def main():
    rows=[];events=[];checks=[];by_year=[]
    for tag in ["main","extension","early","old","reserved","lifetime"]:
        a,b,y=PERIODS[tag];inp=source_for(tag);sy,dates,p=inp[:3];folder=BASE/tag if tag in ("reserved","lifetime") else HIST if tag=="old" else BASE
        cal=pd.read_csv(OUT/f"gap_schedule_{tag if tag in ('old','reserved','lifetime') else 'present'}.txt",sep=" ")
        guard=environment(dates,folder);start=dates.searchsorted(pd.Timestamp(a));end=dates.searchsorted(pd.Timestamp(b),side="right")
        core=(p["volume"][:,start]>0)&(inp[-1]<=start)
        if tag=="lifetime":core=(p["volume"][:,start:end]>0).any(axis=1)
        reference=pd.read_parquet(OUT/f"gap_{tag}.parquet")
        for mode in ([0] if tag=="lifetime" else [0,1,2,3]):
            capital=50000.;pc,po=panic_curve(inp,a,b,mode,capital)
            spring,so,_=run_calendar(inp,a,b,timeline(dates,cal,"base",guard),mode,capital)
            base=(pc+spring)*.5
            z=reference.query("rule=='spring' and style==1 and mode==@mode") if mode<3 else None
            if z is not None:
                err=np.max(abs(base[-1]-z.nav.to_numpy()));assert err<1e-5,(tag,mode,err);checks.append(float(err))
            methods=["base","pre_only","pre_nat","nat_only","both_only","guard","guard_spring","split_pre_nat"]
            for name in methods:
                if name=="base":nav=base;order=so+po
                else:
                    a1=timeline(dates,cal,"pre_nat" if name=="split_pre_nat" else name,guard)
                    h,ordh,logs=run_calendar(inp,a,b,a1,mode,capital if name!="split_pre_nat" else capital/2,
                                             trace=name=="pre_nat" and mode==0)
                    if name=="split_pre_nat":
                        if mode==3:
                            half,ohalf,_=run_calendar(inp,a,b,timeline(dates,cal,"base",guard),mode,capital/2)
                        else:half,ohalf=spring,so
                        nav=.50*pc+.25*(h+half);order=po+ordh+ohalf
                    else:nav=(h+pc)*.5;order=ordh+po
                    if name=="pre_nat" and mode<3:
                        ref=reference.query("rule=='spring_national' and style==1 and mode==@mode")
                        err=np.max(np.abs(nav[-1]-ref.nav.to_numpy()));assert err<1e-5,(tag,mode,err);checks.append(float(err))
                    if name=="pre_nat" and mode==0:
                        log=pd.DataFrame(logs,columns=["j","buy","sell","pnl"])
                        log=log[core[log.j.to_numpy(dtype=int)]]
                        c=log.groupby("buy").pnl.sum()/core.sum()*.5
                        for k,v in c.items():events.append(dict(period=tag,buy=str(dates[k].date()),contribution=v))
                        for label,yr,skip in [("without_2020",2020,None),("without_2024",2024,None),
                                                ("without_best_year",int(c.groupby(dates[c.index].year).sum().idxmax()),None)]:
                            if not dates[start].year<=yr<=dates[end-1].year:continue
                            hh,oo,_=run_calendar(inp,a,b,timeline(dates,cal,name,guard,year=yr),0,capital)
                            by_year.append(dict(period=tag,test=label,year=yr,**report(.5*(hh+pc),base,core,len(sy),oo+po,y)))
                rows.append(dict(period=tag,rule=name,mode=mode,**report(nav,base,core,len(sy),order,y)))
            del pc,spring,base,nav
        print(tag,flush=True)
    pd.DataFrame(rows).to_csv(HERE/"gap_stress.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(events).to_csv(HERE/"holiday_contributions.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(by_year).to_csv(HERE/"gap_exclusions.csv",index=False,encoding="utf-8-sig")
    dump(HERE/"gap_checks.json",dict(comparisons=len(checks),max_nav_error=max(checks)))


if __name__=="__main__":main()
