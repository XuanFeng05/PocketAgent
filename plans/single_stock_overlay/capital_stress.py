"""Fixed two-sleeve strategy at smaller initial endowments, with whole lots and minimum fees."""
import pandas as pd
from study import HERE, OUT, BASE, PERIODS
from gap_stress import run_calendar, panic_curve, source_for, report, timeline, environment


def main():
    rows=[]
    for tag in ("early","main","extension"):
        a,b,y=PERIODS[tag]
        inputs=source_for(tag)
        names,dates,p=inputs[:3]
        first=dates.searchsorted(pd.Timestamp(a))
        mask=(p["volume"][:,first]>0)&(inputs[-1]<=first)
        cal=pd.read_csv(OUT/"before_present.txt",sep=" ")
        gap=pd.read_csv(OUT/"gap_schedule_present.txt",sep=" ")
        nat=timeline(dates,gap,"nat_only",environment(dates,BASE))
        paths=[("original",cal.spring.to_numpy()),("nat_only",nat),("advance",cal.nat_pre_both.to_numpy())]
        for capital in (10000,30000,100000):
            panic,orders=panic_curve(inputs,a,b,3,capital/2)
            base=None
            for name,signal in paths:
                hh,fills,_=run_calendar(inputs,a,b,signal,3,capital/2)
                full=.5*(hh+panic)
                if base is None:base=full
                row=report(full,base,mask,len(names),fills+orders,y)
                rows.append(dict(period=tag,capital=capital,policy=name,**row))
    pd.DataFrame(rows).to_csv(HERE/"capital_stress.csv",index=False,encoding="utf-8-sig")


if __name__=="__main__":main()
