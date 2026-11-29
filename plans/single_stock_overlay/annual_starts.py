"""Independent resets every January; require 100 bars and a quote at each year's start."""
import numpy as np
import pandas as pd

from study import HERE, OUT, PERIODS
from gap_stress import source_for, run_calendar, panic_curve, report


def main():
    rows=[]
    for tag,(start,end,_) in PERIODS.items():
        if tag=="lifetime":
            continue
        inputs=source_for(tag)
        names,dates,market=inputs[:3]
        clock=tag if tag in ("reserved","old") else "present"
        schedule=pd.read_csv(OUT/f"before_{clock}.txt",sep=" ")
        assert pd.DatetimeIndex(pd.to_datetime(schedule.date)).equals(dates)
        for year in range(int(start),pd.Timestamp(end).year+1):
            first=dates.searchsorted(str(year))
            eligible=(market["volume"][:,first]>0)&(inputs[-1]<=first)
            finish=min(end,f"{year}-12-31")
            panic,orders=panic_curve(inputs,str(year),finish,0,50000.)
            curves={}
            for key,rule in [("original","spring"),("advance","nat_pre_both")]:
                nav,fills,_=run_calendar(inputs,str(year),finish,schedule[rule].to_numpy(),0,50000.)
                curves[key]=.5*(panic+nav)
                stat=report(curves[key],curves["original"],eligible,len(names),orders+fills,None)
                rows.append(dict(year=year,until=finish,policy=key,**stat))
    s=pd.DataFrame(rows)
    assert len(s)==60
    s.to_csv(HERE/"annual_fresh.csv",index=False,encoding="utf-8-sig")
    print(s[s.policy=="advance"].nsmallest(5,"positive_rate")[["year","n","positive_rate","median"]].to_string(index=False))


if __name__=="__main__":main()
