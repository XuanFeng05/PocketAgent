import numpy as np
import pandas as pd
from lot_test import source,simulate
from market import HERE,OUT
from pairs import CASES

def main():
    rows=[]
    for name,stages in [("reserved",["reserved"]),("old",["old"]),("recent",["early","main","extension","continuous"])]:
        inp=source(name)
        for tag in stages:
            a,b,y=CASES.get(tag,("1997","2003-12-31",7))
            for factor in (0,1,2,4):
                for real in (False,True):
                    d=simulate(inp,a,b,real,100000.,factor,.1 if factor==0 else 1.);d=d[d.start_ready]
                    pos=d.nav.gt(1+1e-10)
                    rows.append(dict(period=tag,multiple=factor,lots=real,n=len(d),positive=int(pos.sum()),loss=int(d.nav.lt(1-1e-10).sum()),
                        zero_trades=int(d.buys.eq(0).sum()),positive_rate=pos.mean(),q10=d.nav.quantile(.1)-1,median=d.nav.median()-1,
                        median_cagr=d.nav.median()**(1/y)-1 if y else None,median_mdd=d.mdd.median(),worst_mdd=d.mdd.max(),
                        dd_gt15=int(d.mdd.gt(.15).sum()),worst=d.nav.min()-1,goal=int(((d.nav**(1/y)>1.20)&d.mdd.le(.15)).sum()) if y else None))
    s=pd.DataFrame(rows);s.to_csv(HERE/"risk_budget.csv",index=False,encoding="utf-8-sig")
    print(s[s.period.eq("main")&~s.lots].round(4).to_string(index=False))

if __name__=="__main__":main()
