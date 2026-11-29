"""Isolate additional holiday P&L and check fundability in every incumbent study window."""
from datetime import timedelta
import numpy as np
import pandas as pd
from study import HERE,OUT,BASE,J,PERIODS,dump
from old_data import HIST
from gap_stress import run_calendar,panic_curve,source_for,report
from gap import run_period


def civil(ds,spring):
    lunar=pd.read_csv(HERE.parent/"universal_stock_rules/cny.csv").set_index("year").cny.map(pd.Timestamp)
    def weekday(day):
        while day.weekday()>4:day-=timedelta(days=1)
        return day
    mask=np.zeros(2*len(ds),bool)
    for i in np.flatnonzero(spring==1):
        mask[2*i:2*(i+10)]=True
        scheduled=weekday(lunar[ds[i].year]-timedelta(days=1))
        purchase=weekday(scheduled-timedelta(days=1))
        buy=ds.get_indexer([purchase])[0]
        if buy>=0:
            sell=ds.searchsorted(scheduled)
            mask[2*buy+1:2*sell+(sell<len(ds) and ds[sell]==scheduled)]=True
    for y in np.unique(ds.year):
        last=weekday(pd.Timestamp(year=int(y),month=9,day=30))
        first=weekday(last-timedelta(days=1));buy=ds.get_indexer([first])[0]
        if buy>=0:
            sell=ds.searchsorted(pd.Timestamp(year=int(y),month=10,day=2))
            mask[2*buy+1:2*sell]=True
    changes=np.diff(np.r_[0,mask.astype(int)]).reshape(-1,2)
    assert np.max((changes!=0).sum(axis=1))<=1
    return changes[:,0]+2*changes[:,1]


def omissions(tag, dates, base, advance, first, last):
    """Run every counterfactual on the full path, sharing one pass over source bars."""
    years=sorted(set(dates[first:last].year))
    tapes={"date":dates.strftime("%Y-%m-%d"),"spring":base}
    descriptions={}
    for year in years:
        for leg,month_mask in [("cny", dates.month<=3),("national",(dates.month>=9)&(dates.month<=10)),("both",np.ones(len(dates),bool))]:
            window=(dates.year==year)&month_mask
            key=f"{leg}_{year}"
            tapes[key]=np.where(window,base,advance)
            descriptions[key]=(year,leg)
    schedule=OUT/f"omit_schedule_{tag}.txt"
    pd.DataFrame(tapes).to_csv(schedule,sep=" ",index=False)
    books=run_period(tag,PERIODS[tag],schedule,"excluded_"+tag)
    books=books[(books["style"]==1)&(books["mode"]==0)&(books.ready==1)]
    ref=books[books.rule=="spring"].set_index("symbol").nav
    result=[]
    for key,part in books.groupby("rule"):
        if key=="spring":continue
        year,leg=descriptions[key];v=part.set_index("symbol")
        b=ref.loc[v.index];assert len(v)==len(ref)
        win=v.nav.gt(1+1e-10);loss=v.nav.lt(1-1e-10)
        result.append(dict(period=tag,omit_year=year,leg=leg,n=len(v),positive_rate=win.mean(),
                           median=v.nav.median()-1,median_mdd=v.mdd.median(),
                           rescued=int((b.lt(1-1e-10)&win).sum()),lost=int((b.gt(1+1e-10)&loss).sum())))
    return result


def main():
    records=[];omits=[];checks=[];paired=[];per_name=[];years=[];gains=[]
    for tag in ["main","extension","early","old","reserved","lifetime"]:
        a,b,y=PERIODS[tag];inp=source_for(tag);sy,ds,p=inp[:3]
        clock=tag if tag in ("lifetime","old","reserved") else "present"
        cal=pd.read_csv(OUT/f"before_{clock}.txt",sep=" ")
        base_rule=cal.spring.to_numpy();new_rule=cal.nat_pre_both.to_numpy()
        first=ds.searchsorted(pd.Timestamp(a));last=ds.searchsorted(pd.Timestamp(b),side="right")
        core=(p["volume"][:,first]>0)&(inp[-1]<=first)
        if tag=="lifetime":core=(p["volume"][:,first:last]>0).any(axis=1)
        current=pd.read_parquet(OUT/f"before_{tag}.parquet");civil_rule=civil(ds,base_rule)
        if tag!="lifetime":omits.extend(omissions(tag,ds,base_rule,new_rule,first,last))
        for mode in ([0] if tag=="lifetime" else [0,1,2,3]):
            panic,po=panic_curve(inp,a,b,mode,50000.)
            baseh,bo,_=run_calendar(inp,a,b,base_rule,mode,50000.)
            base=.5*(panic+baseh)
            for key,signal in [("original",base_rule),("advance",new_rule),("civil",civil_rule)]:
                if key=="original":curve,orders=base,po+bo
                else:
                    hh,ho,_=run_calendar(inp,a,b,signal,mode,50000.)
                    curve=.5*(hh+panic);orders=po+ho
                if key in ("original","advance") and mode<3:
                    name="spring" if key=="original" else "nat_pre_both"
                    ref=current[(current.rule==name)&(current["mode"]==mode)&(current["style"]==1)].set_index("symbol").loc[sy]
                    err=max(abs(curve[-1]-ref.nav))
                    assert err<1e-5,(tag,key,mode,err)
                    peak=np.ones(len(sy));dd=np.zeros(len(sy))
                    for end_of_day in curve:
                        peak=np.maximum(peak,end_of_day);dd=np.maximum(dd,1-end_of_day/peak)
                    assert np.max(abs(dd-ref.mdd))<1e-5,(tag,key,mode,"drawdown")
                    np.testing.assert_array_equal(orders,ref.orders)
                    checks.append(float(err))
                stat=report(curve,base,core,len(sy),orders,y)
                positive=curve[-1,core]>1+1e-9
                if key=="advance" and mode==0:
                    per_name.extend([(tag,s,float(v),float(q)) for s,v,q in zip(sy[core],curve[-1,core],base[-1,core])])
                    # Rebase each calendar year's NAV without pretending its start is a fresh cash account.
                    for yr in sorted(set(ds[first:last].year)):
                        ix=np.flatnonzero(ds[first:last].year==yr)
                        initial=curve[ix[0]-1,core] if ix[0] else np.ones(core.sum())
                        baseline=base[ix[0]-1,core] if ix[0] else np.ones(core.sum())
                        valid=(initial>0)&(baseline>0)
                        this=curve[ix[-1],core][valid]/initial[valid]-1
                        other=base[ix[-1],core][valid]/baseline[valid]-1
                        years.append(dict(period=tag,year=yr,comparable=len(this),positive=np.mean(this>1e-9),
                                        baseline_positive=np.mean(other>1e-9),median=np.median(this),baseline_median=np.median(other)))
                records.append(dict(period=tag,policy=key,mode=mode,**stat))
            del panic,baseh,base,curve
        print(tag,flush=True)
    s=pd.DataFrame(records);s.to_csv(HERE/"candidate_stress.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(omits).to_csv(HERE/"candidate_exclusions.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(years).to_csv(HERE/"candidate_years.csv",index=False,encoding="utf-8-sig")
    d=pd.DataFrame(per_name,columns=["period","symbol","nav","base"])
    d.to_parquet(OUT/"candidate_names.parquet",index=False)
    wide=d.pivot(index="symbol",columns="period",values="nav");old=d.pivot(index="symbol",columns="period",values="base")
    for cols in [["main","early"],["main","early","old"],["reserved","old","early","main","extension"]]:
        z=wide[cols].dropna();prior=old.loc[z.index,cols]
        paired.append(dict(periods="/".join(cols),n=len(z),all_positive=(z>1+1e-9).all(axis=1).sum(),
                           baseline=(prior>1+1e-9).all(axis=1).sum()))
    pd.DataFrame(paired).to_csv(HERE/"candidate_common.csv",index=False,encoding="utf-8-sig")
    dump(HERE/"candidate_validation.json",dict(independent_terminal_comparisons=len(checks),max_absolute_error=max(checks)))
    print(s.query("period=='main'")[["policy","mode","positive_rate","median","median_cagr","median_mdd"]].round(4).to_string(index=False))


if __name__=="__main__":main()
