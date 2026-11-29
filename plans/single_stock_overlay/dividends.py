"""Create trade-date windows strictly from prior payments or already occurred ex-dividend days."""
import calendar
import hashlib
from datetime import timedelta
import numpy as np
import pandas as pd
from study import J,BASE,OUT,loadpan
from old_data import HIST,load

def windows(names,dates,events):
    flags=np.zeros((len(dates),len(names)),np.uint8)
    lookup={s:i for i,s in enumerate(names)}
    acts=events[(events.category==1)&(events.cash>0)&events.symbol.isin(names)].copy()
    acts["day"]=pd.to_datetime(acts.date.astype(str));acts["year"]=acts.day.dt.year
    # A deterministic historical representative; no new year's payments participate.
    rep=acts.sort_values(["cash","day"],ascending=[False,True]).drop_duplicates(["symbol","year"])
    annual={int(y):g.set_index("symbol").day for y,g in rep.groupby("year")}
    predictions=[]
    def set_window(j,a,b,bit):
        first=dates.searchsorted(a);stop=dates.searchsorted(b)
        if first<stop:flags[first:stop,j]|=1<<bit
    for year in sorted(np.unique(dates.year)):
        prev=pd.concat([annual.get(year-k,pd.Series(dtype="datetime64[ns]")).rename(k) for k in (1,2,3)],axis=1)
        current={}
        for r in prev.dropna(thresh=2).itertuples():
            seen=[x for x in r[1:] if pd.notna(x)]
            months=[x.month for x in seen];m=max(months,key=months.count)
            if months.count(m)<2:continue
            d=int(np.median([x.day for x in seen if x.month==m]))
            day=pd.Timestamp(year=int(year),month=int(m),day=min(d,calendar.monthrange(int(year),int(m))[1]))
            current[r.Index]=day
        # Date permutation only among the same eligible names for this same year.
        shuffled=sorted(current,key=lambda s:hashlib.sha256(f"divwindow|{year}|{s}".encode()).digest())
        peers={s:shuffled[(i+1)%len(shuffled)] for i,s in enumerate(shuffled)}
        for s,day in current.items():
            j=lookup[s];offset=timedelta(days=20);first=day.replace(day=1)
            formed=pd.Timestamp(year=int(year),month=1,day=1)
            set_window(j,max(formed,day-offset),day,0)
            set_window(j,first,first+pd.offsets.MonthBegin(1),1)
            peer_day=current[peers[s]];set_window(j,max(formed,peer_day-offset),peer_day,3)
            shifted=day+timedelta(days=60);set_window(j,shifted-offset,shifted,4)
            predictions.append((year,s,str(day.date()),str(peer_day.date())))
    for row in acts.itertuples():
        i=dates.searchsorted(row.day,side="right")
        if row.day>=dates[0] and i<len(dates):flags[i:i+10,lookup[row.symbol]]|=1<<2
    return flags,pd.DataFrame(predictions,columns=["year","symbol","prediction","placebo"])


def main():
    a=pd.read_parquet(J/"market_actions.parquet")
    for key,folder in [("present",None),("old",HIST),("reserved",BASE/"reserved"),("lifetime",BASE/"lifetime")]:
        sy,dates,_=load(folder) if folder is not None else loadpan("all")
        f,p=windows(sy,dates,a)
        f.tofile(OUT/f"div_{key}.bin");p.to_parquet(OUT/f"div_predictions_{key}.parquet",index=False)
        if key=="present":
            # Stop partway through a dividend year and replace future actions with no information.
            cut=dates.get_loc("2024-06-17");short,_=windows(sy,dates[:cut+1],a[a.date<=20240617])
            np.testing.assert_array_equal(f[:cut+1],short)
        print(key,"predicted company-years",len(p),flush=True)


if __name__=="__main__":main()
