"""Causal market-wide conditions; each stock account has its own cash."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"indicator_selection"))
from data import J,R,OUT as PRIOR,loadpan,dump,sha
OUT=J/"universal_stock_rules";OUT.mkdir(exist_ok=True)


def make(names,dates,p,output):
    valid_counts=np.zeros(len(dates));above=np.zeros(len(dates));n=np.zeros(len(dates));up=np.zeros(len(dates));down=np.zeros(len(dates));returns=np.zeros(len(dates))
    for j in range(len(names)):
        idx=np.flatnonzero(p["volume"][j]>0)
        if len(idx)<2:continue
        c=p["close"][j,idx]
        sma=pd.Series(c).rolling(120).mean().to_numpy();ok=np.isfinite(sma)
        above[idx[ok]]+=c[ok]>sma[ok];valid_counts[idx[ok]]+=1
        rr=c[1:]/c[:-1]-1
        # Use consecutive market days for market impulse. A resumption gap does not set market timing.
        use=np.diff(idx)==1;ii=idx[1:][use];returns[ii]+=rr[use];up[ii]+=rr[use]>0;down[ii]+=rr[use]<0;n[ii]+=1
    breadth=above/np.maximum(1,valid_counts);pct_up=up/np.maximum(1,n);avg=returns/np.maximum(1,n)
    panic=-1000;last_attack=-1000;last_recovery=-1000;result=[]
    for i in range(len(dates)):
        recover=attack=False
        if valid_counts[i]>=100:
            if breadth[i]<=.15:panic=i
            if i>0 and breadth[i-1]<.25<=breadth[i] and i-panic<=40:
                recover=True;last_recovery=i;panic=-1000
            if i-last_attack>20 and i>=10 and breadth[i-9:i+1].min()<=.25 and pct_up[i]>=.8 and avg[i]>=.02:
                attack=True;last_attack=i
        result.append((str(dates[i].date()),breadth[i],pct_up[i],avg[i],int(recover),int(attack),last_recovery))
    d=pd.DataFrame(result,columns=["date","breadth","rising","ew_return","repair","attack","last_repair"])
    frac=pd.Series(up/np.maximum(1,up+down)).ewm(span=10,adjust=False).mean()
    thrust=(frac>.615)&(frac.shift(1)<=.615)&(frac.shift(1).rolling(10).min()<.40)
    flush=(pct_up<=.10)&(avg<=-.03)&(n>=100)
    def spaced(flag,gap):
        a=np.zeros(len(flag),dtype=int);last=-10000
        for i,on in enumerate(flag):
            if on and i-last>gap:a[i]=1;last=i
        return a
    f=pd.Series(flush.astype(int))
    d["thrust"]=thrust.astype(int)
    d["wash"]=spaced(flush,10)
    d["double_wash"]=spaced(flush&(f.rolling(5).sum()>=2),10)
    d["snap"]=spaced((f.shift(1).rolling(5).max()==1)&(pct_up>=.80)&(avg>=.02),10)
    d["rare"]=d.snap*(pd.Series(breadth).rolling(10).min()<=.15)
    d["long_repair"]=spaced((d.breadth>=.5)&(d.breadth.shift(1)<.5)&(d.breadth.shift(1).rolling(60).min()<=.2),60)
    d.to_csv(output,index=False,sep=" ",float_format="%.12g")
    return d


if __name__=="__main__":
    sy,ds,p=loadpan("all");make(sy,ds,p,OUT/"market.txt")
