from old_data import HIST
from run import HERE,OUT,execute,tables
import pandas as pd

if __name__=="__main__":
    result=execute("old","2004-01-01","2013-12-31",source=(HIST,HIST/"bars.bin",HIST/"market.txt"))
    cases=pd.DataFrame(tables(result,"old",10))
    cases.to_csv(HERE/"older_summary.csv",index=False,encoding="utf-8-sig")
    print(cases[(cases["sample"]=="inception")&(cases["mode"]==0)].nlargest(8,"positive_rate")[["rule","n","positive_rate","median","q10","median_mdd"]].round(3).to_string(index=False))
