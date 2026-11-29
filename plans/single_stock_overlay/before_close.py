"""Calendar-day intentions are generated without reading any price or return."""
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
import numpy as np
import pandas as pd
from gap import run_period,summarize
from gap_stress import timeline,environment
from study import BASE,OUT,HERE,PERIODS
from old_data import HIST

def prep(tag,folder):
    g=pd.read_csv(OUT/f"gap_schedule_{tag}.txt",sep=" ")
    ds=pd.DatetimeIndex(pd.to_datetime(g.date))
    spring=np.flatnonzero(g.spring==1);national=np.flatnonzero(g.national_gap==-1)
    cols={"date":g.date,"spring":g.spring,"pre_nat":g.spring_national}
    d0=[(2*i,2*(i+10)) for i in spring]
    n0=[(2*(i-1)+1,2*i) for i in national if i>=1]
    prev=lambda t,op=1:[(2*(i-2)+op,2*(i-1)+1) for i in t if i>=2]
    def encode(pairs):
        mask=np.zeros(len(ds)*2,bool)
        for a,b in pairs:mask[a:b]=True
        edges=np.diff(np.r_[0,mask.astype(int)]).reshape(-1,2)
        assert np.max(np.sum(edges!=0,axis=1))<=1
        return edges[:,0]+2*edges[:,1]
    for label,orders in [("last_cny",prev(spring)),("last_national",prev(national)),("base_pre_cny",d0+prev(spring)),
           ("base_pre_national",d0+prev(national)),("base_pre_both",d0+prev(spring)+prev(national)),
           ("nat_pre_cny",d0+n0+prev(spring)),("nat_pre_both",d0+n0+prev(spring)+prev(national)),
           ("nat_pre_both_open",d0+n0+prev(spring,0)+prev(national,0))]:
        cols[label]=encode(orders)
    for k in [4,8]:
        events=np.flatnonzero(g[f"weekend{k}"]==-1)
        cols[f"weekend_pre{k}"]=encode(d0+prev(events))
    for label,shift in [("civil_nat",1),("civil_pre1",1),("civil_pre2",2)]:
        hh=pd.read_csv(HERE.parent/"universal_stock_rules/cny.csv").set_index("year").cny.map(pd.Timestamp)
        pairs=[]
        for i in spring:
            day=hh.loc[ds[i].year]-timedelta(days=shift)
            while day.dayofweek>4:day-=timedelta(days=1)
            j=ds.get_indexer([day])[0]
            pairs.append((2*j+1 if label!="civil_nat" and 0<=j<i else 2*i,2*(i+10)))
        for y in pd.unique(ds.year):
            day=pd.Timestamp(year=int(y),month=9,day=30)
            while day.dayofweek>4:day-=timedelta(days=1)
            j=ds.get_indexer([day])[0];e=ds.searchsorted(pd.Timestamp(year=int(y),month=10,day=2))
            if 0<=j<e:pairs.append((2*j+1,2*e))
        cols[label]=encode(pairs)
    pd.DataFrame(cols).to_csv(OUT/f"before_{tag}.txt",index=False,sep=" ")

def main():
    for tag,folder in [("present",BASE),("old",HIST),("reserved",BASE/"reserved"),("lifetime",BASE/"lifetime")]:prep(tag,folder)
    def worker(item):
        tag,spec=item;key=tag if tag in ("old","reserved","lifetime") else "present"
        d=run_period(tag,spec,OUT/f"before_{key}.txt","before_"+tag)
        d.to_parquet(OUT/f"before_{tag}.parquet",index=False)
        orig=pd.read_parquet(OUT/f"gap_{tag}.parquet")
        for rule,against in [("spring","spring"),("pre_nat","spring_national")]:
            val=d[d.rule==rule];ref=orig[orig.rule==against]
            for f in ["nav","mdd","orders"]:np.testing.assert_allclose(val[f],ref[f],rtol=1e-11,atol=1e-11)
        return summarize(tag,d,spec[2])
    with ThreadPoolExecutor(max_workers=2) as ex:rows=[r for t in ex.map(worker,PERIODS.items()) for r in t]
    res=pd.DataFrame(rows);res.to_csv(HERE/"before_results.csv",index=False,encoding="utf-8-sig")
    print(res.query("period=='main' and mode==0 and style==1 and sample=='inception'")[["rule","positive_rate","med_cagr","mdd","rescued","lost"]].round(4).to_string(index=False))

if __name__=="__main__":main()
