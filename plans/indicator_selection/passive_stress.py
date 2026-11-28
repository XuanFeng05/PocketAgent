"""Second matcher for the low-volatility passive control, including whole-lot/minimum-fee stress."""
import math
import numpy as np
import pandas as pd

from data import HERE,OUT,loadpan
from evaluate import subset
from formation import schedules
from ledger import market_marks


def main():
    sy,dates,p=loadpan("all");sched=schedules(sy);mark,stale=market_marks(p)
    cal=pd.read_csv(OUT/"sessions.txt",sep=" ",header=None);raw=np.load(OUT/"raw_open.npy",mmap_mode="r")
    control=pd.read_parquet(OUT/"passive_curves.parquet")
    results=[];checks=[]
    for stage,start,end in [("early","2014","2021-12-31"),("main","2022","2026-11-27")]:
        days=np.flatnonzero((dates>=start)&(dates<=end))
        for n in (5,20):
            for mode,rate in [("free",0.),("base",.001),("double",.002),("locked",.001),("lots",.001)]:
                stress=mode in ("locked","lots");lots=mode=="lots"
                fee=lambda x: min(x,max(5.,rate*x)) if lots and x else x*rate
                held={};cash=1e5;lastq=None;rows=[]
                for i in days:
                    q=int(cal.iloc[i,1]);buys=sells=blocks=0;fees=turn=0.
                    if q!=lastq:
                        chosen=set(map(int,sched[q][0]["low_vol"][:n]));universe=sorted(set(held)|chosen)
                        def value(j):
                            if p["volume"][j,i]>0:return p["open"][j,i]
                            if p["flags"][j,i]==2 or (stress and stale[j,i]):return 0.
                            return mark[j,i-1]
                        op={j:value(j) for j in universe}
                        before=cash+sum(qty*op[j] for j,qty in held.items())
                        want={j:before/((1+rate)*n) if j in chosen else 0. for j in universe}
                        changes={j:want[j]-held.get(j,0.)*op[j] for j in universe}
                        possible=[]
                        for j in universe:
                            delta=changes[j]
                            if abs(delta)<before*1e-13:continue
                            flat=stress and abs(p["high"][j,i]-p["low"][j,i])<1e-9
                            locked=flat and ((delta>0 and op[j]>1.047*mark[j,i-1]) or (delta<0 and op[j]<.953*mark[j,i-1]))
                            if not p["volume"][j,i]>0 or locked:blocks+=1;continue
                            if delta>0:possible.append(j);continue
                            sale=-delta
                            if lots and j in chosen:
                                lot=raw[j,i]*100;sale=math.floor(sale/lot)*lot
                            if sale<=0:continue
                            cost=fee(sale);cash+=sale-cost;fees+=cost;turn+=sale
                            held[j]-=sale/op[j];sells+=1
                            if j not in chosen or held[j]<1e-12:held.pop(j,None)
                        need=sum(changes[j]+fee(changes[j]) for j in possible)
                        scale=min(1.,cash/need) if need else 1.
                        for j in possible:
                            amount=scale*changes[j]
                            if lots:
                                lot=raw[j,i]*100;count=int(amount/lot)
                                while count and count*lot+fee(count*lot)>cash+1e-8:count-=1
                                if count<(2 if sy[j].startswith("688") else 1):blocks+=1;continue
                                amount=count*lot
                            if amount<=before*1e-13:continue
                            cost=fee(amount);cash-=amount+cost;fees+=cost;turn+=amount
                            held[j]=held.get(j,0.)+amount/op[j];buys+=1
                        after=cash+sum(qty*op[j] for j,qty in held.items())
                        assert abs(before-after-fees)<1e-6 and cash>=-1e-6
                        turn/=before;lastq=q
                    nav=cash+sum(units*(0. if stress and stale[j,i] else mark[j,i]) for j,units in held.items())
                    rows.append((str(dates[i].date()),nav,cash,buys,sells,turn,fees,blocks))
                g=pd.DataFrame(rows,columns=["date","nav","cash","buys","sells","turnover","fees","blocked"])
                if mode=="base":
                    ref=control[(control.run==stage)&(control.selector=="low_vol")&(control.slots==n)]
                    difference=float(np.abs(g.nav.to_numpy()-ref.nav.to_numpy()).max())
                    assert difference<1e-5,(stage,n,difference)
                    checks.append(difference)
                for period,a,b,y in ([("2014–2021",start,end,8)] if stage=="early" else [("2022–2025",start,"2025-12-31",4),("2026YTD","2026",end,None)]):
                    results.append(dict(run=stage,slots=n,mode=mode,period=period,**subset(g,a,b,y)))
    pd.DataFrame(results).to_csv(HERE/"passive_stress.csv",index=False,encoding="utf-8-sig")
    print("independent unrounded control maximum RMB difference",max(checks))
    print(pd.DataFrame(results).query('slots==5 and period=="2022–2025"')[["mode","cagr","mdd","total","blocked"]].to_string(index=False))


if __name__=="__main__":main()
