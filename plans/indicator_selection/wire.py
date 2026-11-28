"""Serialize compact, dated inputs for the shared-cash engine."""
import numpy as np
import pandas as pd

from data import OUT,loadpan
from formation import SELECTORS,RANDOM,schedules


def write_lists(schedule,path):
    sels=("pool",*SELECTORS,*RANDOM)
    with path.open("w") as f:
        for t,byrule in schedule.items():
            for r,choices in byrule.items():
                for k,s in enumerate(sels):
                    a=choices[s]
                    print(t,r,k,len(a),*a,file=f)
def main():
    names,dates,_=loadpan("all")
    schedule=schedules(names)
    write_lists(schedule,OUT/"lists.txt")
    index=pd.read_parquet(OUT/"index.parquet").close
    monthends=np.flatnonzero(dates[:-1].to_period("M")!=dates[1:].to_period("M"))
    values=index.iloc[monthends]
    averages=values.rolling(10).mean()
    prev=-1;gate=False;marked=dict(zip(monthends,values.gt(averages)))
    with (OUT/"sessions.txt").open("w") as f:
        for t,date in enumerate(dates):
            if t-1 in schedule:prev=t-1
            if t-1 in marked:gate=bool(marked[t-1])
            print(str(date.date()),prev,int(gate),int(date.to_period("W-SUN").ordinal),file=f)
    raw=np.load(OUT/"raw_open.npy",mmap_mode="r")
    with (OUT/"raw_open.bin").open("wb") as f:
        for t in range(0,len(dates),32):
            raw[:,t:t+32].T.astype("<f8",copy=False).tofile(f)


if __name__=="__main__":main()
