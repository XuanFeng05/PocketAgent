"""Scheduled pre-holiday closes, post-holiday opens, individual account evidence, no future-price signal."""
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
import subprocess
from pathlib import Path
import numpy as np
import pandas as pd
from study import HERE,OUT,BASE,J,R,PERIODS,lifetime_cagr
from old_data import HIST


def instructions(key,folder):
    s=pd.read_csv(folder/"pair_days.txt",sep=" ");dates=pd.DatetimeIndex(pd.to_datetime(s.day))
    rows={"date":s.day,"spring":s.ten}
    springs=np.flatnonzero(s.ten==1)
    def holiday(m):
        res=[]
        for i in range(1,len(dates)):
            d=dates[i];h=pd.Timestamp(year=d.year,month=m,day=1)
            if dates[i-1]<h<=d and (d-dates[i-1]).days>=4:res.append(i)
        return res
    nats=holiday(10);may=holiday(5)
    def tape(episodes):
        col=np.zeros(len(dates),int)
        for i,offset,duration,close in sorted(episodes):
            a=i+offset;b=i+duration
            if a<1 or a>=len(col):continue
            assert col[a]==0
            col[a]=2 if close else 1
            if b<len(col):col[b]=-1
        return col
    for label,offset,duration,close in [("last_close",-1,10,1),("last_open",-1,10,0),("day2_close",-2,10,1),
                                         ("first_close",0,10,1),("jump",-1,0,1),("jump_last_open",-1,0,0)]:
        rows[label]=tape([(i,offset,duration,close) for i in springs])
    for name,extra in [("national",nats),("may",may),("both",nats+may)]:
        rows[name+"_gap"]=tape([(i,-1,0,1) for i in extra])
        rows["spring_"+name]=tape([(i,-1,10,1) for i in springs]+[(i,-1,0,1) for i in extra])
    # Two ex ante fixed weekend controls, one four and one eight weeks before the CNY reopening.
    for n in (4,8):
        hits=[]
        for i in springs:
            target=dates[i]-timedelta(weeks=n)
            j=dates.searchsorted(target)
            while j>0 and ((dates[j]-dates[j-1]).days not in (3,4) or dates[j].dayofweek!=0):j-=1
            if j>0:hits.append(j)
        rows[f"weekend{n}"]=tape([(i,-1,0,1) for i in sorted(set(hits))])
    df=pd.DataFrame(rows);df.to_csv(OUT/f"gap_schedule_{key}.txt",sep=" ",index=False)
    return df


def run_period(stage,datespec,cal=None,tag=None):
    a,b,yrs=datespec
    special=stage in ("reserved","old","lifetime")
    folder=HIST if stage=="old" else BASE/stage if special else J/"all";sig=folder if special else BASE
    path=OUT/f"gap_{tag or stage}.csv"
    subprocess.run([str(R/"runtime_layer/tmp/reopen_rule.exe"),str(folder),str(folder/"bars.bin"),str(sig/"market.txt"),
                    str(cal or (OUT/f"gap_schedule_{stage if special else 'present'}.txt")),a,b,str(path)],check=True)
    d=pd.read_csv(path,low_memory=False)
    return d

def summarize(stage,d,yrs):
    base=d[(d.rule=="spring")&(d["style"]==1)].set_index(["symbol","mode"])
    rows=[]
    for (rule,style,mode),g in d.groupby(["rule","style","mode"]):
        for sample,z in [("inception",g[g.ready==1]),("all",g[g.quoted>0])]:
            z=z.set_index("symbol");b=base.xs(mode,level=1).loc[z.index];win=z.nav.gt(1+1e-10);loss=z.nav.lt(1-1e-10)
            growth=z.nav**(1/yrs)-1 if yrs else pd.Series(np.nan,index=z.index)
            if stage=="lifetime":growth=lifetime_cagr(z.nav,z.anchor,PERIODS[stage][1])
            rows.append(dict(period=stage,rule=rule,style=style,mode=mode,sample=sample,n=len(z),positive=int(win.sum()),
                negative=int(loss.sum()),zero=int(z.orders.eq(0).sum()),positive_rate=win.mean(),median=z.nav.median()-1,
                med_cagr=growth.median() if growth.notna().any() else None,mdd=z.mdd.median(),q10=z.nav.quantile(.1)-1,worst=z.nav.min()-1,
                q90_mdd=z.mdd.quantile(.9),worst_dd=z.mdd.max(),orders=z.orders.median(),
                rescued=int((b.nav.lt(1-1e-10)&win).sum()),lost=int((b.nav.gt(1+1e-10)&loss).sum()),
                annual20_dd15=int((growth.gt(.20)&z.mdd.le(.15)).sum()) if growth.notna().any() else None))
    return rows

def main():
    for k,f in [("reserved",BASE/"reserved"),("old",HIST),("present",BASE),("lifetime",BASE/"lifetime")]:instructions(k,f)
    def part(item):
        stage,spec=item;d=run_period(stage,spec)
        # Exactly half of the seasonal allocation on each entry date, from independently compounded sleeves.
        d.to_parquet(OUT/f"gap_{stage}.parquet",index=False)
        orig=pd.read_parquet(BASE/("lifetime_stocks.parquet" if stage=="lifetime" else f"pair_{stage}.parquet")).query("rule=='pair_post10'").set_index(["symbol","mode"]).sort_index()
        ctrl=d.query("rule=='spring' and style==1").set_index(["symbol","mode"]).sort_index()
        assert orig.index.equals(ctrl.index)
        for key in ["nav","mdd","exposed"]:np.testing.assert_allclose(orig[key],ctrl[key],atol=1e-10,rtol=1e-11)
        return summarize(stage,d,spec[2])
    with ThreadPoolExecutor(max_workers=2) as ex:rows=[r for group in ex.map(part,PERIODS.items()) for r in group]
    d=pd.DataFrame(rows);d.to_csv(HERE/"gap_results.csv",index=False,encoding="utf-8-sig")
    print(d.query("sample=='inception' and style==1 and mode==0 and rule in ['spring','last_close','spring_both']").pivot(index="rule",columns="period",values="positive_rate").round(4).to_string())

if __name__=="__main__":main()
