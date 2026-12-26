from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from study_policy import HERE,OUT,PERIODS,inputs,schedule,replay,summarize
from reaction import condition


def build():
    ds,m,core=inputs();e=pd.read_csv(HERE/"trade_dates.csv")
    idx=ds.get_indexer(pd.to_datetime(e.entry));ann=pd.to_datetime(e.announcement)
    tape=np.zeros(len(ds),np.uint64)
    for bit,known in enumerate([[],["2024-09-24","2025-05-07"],["2024-09-24"],["2025-05-07"]]):
        i=idx.copy();which=e.announcement.isin(known);i[which]=ds.get_indexer(ann[which])
        tape[i]|=np.uint64(1<<bit)
    confirmation,_=condition(ds,idx,m);tape|=((confirmation>>np.uint64(1))&np.uint64(1))<<np.uint64(4)
    schedule(core,tape,"auction")


def main():
    build();rows=[]
    for tag in ("all","main"):
        a,b=PERIODS[tag];d=replay(a,b,"auction_"+tag,"auction",option="auction")
        rows+=summarize(d,tag,a,b)
    pd.DataFrame(rows).to_csv(HERE/"auction_results.csv",index=False,encoding="utf-8-sig")
    def window(y):
        a=str(y)+"-01-01";b=f"{y+3}-12-31";d=replay(a,b,"four_"+str(y),"auction",option="auction_quick")
        return [r for r in summarize(d,f"{y}–{y+3}",a,b) if r["sample"]=="inception" and r["rule"] in ("base","next","persist10")]
    with ThreadPoolExecutor(max_workers=2) as ex:rows=[r for batch in ex.map(window,range(2009,2023)) for r in batch]
    pd.DataFrame(rows).to_csv(HERE/"four_years.csv",index=False,encoding="utf-8-sig")


if __name__=="__main__":main()
