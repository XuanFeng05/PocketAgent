"""Precomputable date intervals. Shifts are in natural days, not days indexed by future prices."""
import hashlib
import numpy as np
import pandas as pd
from market import HERE,OUT,loadpan
from old_data import HIST,load

NAMES=["spring","national","both","spring_pre","spring_post","both_half","both_stop","both_ma20","earlier5","later5","shift_m56","shift_m28","shift_p28","shift_p56","month_edge",*(f"placebo{i}" for i in range(1,11))]


def calendar_wire(dates,path):
    lunar=pd.read_csv(HERE/"cny.csv").set_index("year").cny.map(pd.Timestamp).to_dict()
    with path.open("w") as f:
        print("date",*NAMES,file=f)
        state={key:False for key in NAMES}
        for t,day in enumerate(dates):
            y=day.year;spring=lunar[y];autumn=pd.Timestamp(y,10,1)
            def near(h,a,b):return a<=(day-h).days<b
            def season(shift):return any(near(h+pd.Timedelta(days=shift),-10,10) for h in (spring,autumn))
            holiday=season(0)
            on=dict(spring=near(spring,-10,10),national=near(autumn,-10,10),both=holiday,spring_pre=near(spring,-10,-2),
                    spring_post=near(spring,1,15),both_half=holiday,both_stop=holiday,both_ma20=holiday,
                    earlier5=season(-5),later5=season(5),shift_m56=season(-56),shift_m28=season(-28),shift_p28=season(28),shift_p56=season(56),
                    month_edge=(day.day<=4 or (day.days_in_month-day.day)<=2))
            for i in range(1,11):
                code=int.from_bytes(hashlib.sha256(f"control-{i}-{y}".encode()).digest()[:8],"big")
                # One date in each half year, away from the actual holiday interval.
                h1=pd.Timestamp(year=y,month=3,day=1)+pd.Timedelta(days=code%100)
                h2=pd.Timestamp(year=y,month=7,day=15)+pd.Timedelta(days=(code//100)%140)
                if abs((h2-autumn).days)<20:h2+=pd.Timedelta(days=42)
                on[f"placebo{i}"]=near(h1,-10,10) or near(h2,-10,10)
            actions=[int(on[k])-int(state[k]) for k in NAMES];state=on
            print(day.date(),*actions,file=f)


if __name__=="__main__":
    for dates,folder in [(loadpan("all")[1],OUT),(load()[1],HIST)]:
        calendar_wire(dates,folder/"holiday.txt")
