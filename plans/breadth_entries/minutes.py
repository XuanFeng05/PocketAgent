"""Like-for-like entry prices from the two available raw local 5-minute archives.

These conditional coverage samples are not a substitute for the full daily panel.
"""
from archive import OUT,ROOT,Market,np,pd,COST
from engine import dates,executable
from market import market,anchors
from dense import picks
from session_limits import guard
import pyarrow.parquet as pq
import time

START=pd.Timestamp("2020-01-01")
FIELDS="datetime open high low close amount volume".split()
MINUTES=np.r_[np.arange(575,691,5),np.arange(785,901,5)]


def read(p):
    x=pq.ParquetFile(p).read(columns=FIELDS,use_threads=False).to_pandas()
    return x.sort_values("datetime").set_index("datetime")


def extract(m):
    f=market(m)
    ts=[t for t in anchors(f,*dates(m,"full"),20,0,"dual") if m.dates[t]>=START]
    meta={t:(m.bar[t]["valid"]>0,picks(m,t)["discount_q"],executable(m,t+1)) for t in ts}
    wanted={m.dates[t+1]:t for t in ts}
    source=ROOT/"runtime_layer"
    universe=pd.read_csv(OUT.parent/"all_ashare_20261129"/"universe.csv")
    files={r.symbol:source/"tdx_data"/r.source for r in universe.itertuples()}
    local={p.parent.name.replace("_","."):p for p in (source/"data/market_parts").glob("bucket=*/*/5min_none.parquet")}
    records=[]
    start=time.monotonic()
    for i,sym in enumerate(m.names):
        if i%100==0:guard()
        if i and i%1000==0:print(i,len(records),round(time.monotonic()-start,1),flush=True)
        for src,path in [("tdx",files[sym].with_name("5min_none.parquet")),("research",local.get(sym))]:
            if not path or not path.is_file():continue
            d=read(path)
            for day,t in wanted.items():
                valid,selected,buy=meta[t]
                if not valid[i] or not buy[i]:continue
                j,k=d.index.searchsorted([day,day+pd.Timedelta(days=1)])
                if k==j:continue
                w=d.iloc[j:k]
                a=m.bar[t+1,i]
                record=dict(symbol=sym,t=t,i=i,date=m.days[t],entry=m.days[t+1],source=src,
                            picked=bool(selected[i]),n=len(w),consistent=False,complete=False)
                records.append(record)
                if len(w)!=48:continue
                minutes=(w.index.hour*60+w.index.minute).to_numpy()
                if not np.array_equal(minutes,MINUTES) or w.index.has_duplicates:continue
                vals=w.to_numpy(dtype=float)
                if not np.isfinite(vals).all() or (vals[:,:4]<=0).any() or (vals[:,4:]<0).any():continue
                if (vals[:,1]<vals[:,[0,2,3]].max(1)-1e-5).any() or (vals[:,2]>vals[:,[0,1,3]].min(1)+1e-5).any():continue
                o,h,l,c,am,v=vals.T
                record["complete"]=True
                expected=np.array([a["op"],a["h"]*a["px"]/a["c"],a["l"]*a["px"]/a["c"],a["px"]])
                observed=np.array([o[0],h.max(),l.min(),c[-1]])
                record["gap"]=float(np.max(np.abs(observed-expected)))
                if record["gap"]>.01001 or v[0]<=0:continue
                record["consistent"]=True
                record["open"]=a["op"]
                for name,ix in [("close5",0),("close15",2),("close30",5),("close60",11),
                                ("morning",23),("close1430",41),("close",47)]:
                    if v[ix]>0:record[name]=c[ix]
                for name,size in [("vwap5",1),("vwap30",6),("vwapday",48)]:
                    avg=am[:size].sum()/v[:size].sum()
                    if l[:size].min()-.011<=avg<=h[:size].max()+.011:
                        record[name]=avg
    pd.DataFrame(records).to_parquet(OUT/"minute_quotes.parquet",index=False)


def summarize(m):
    quotes=pd.read_parquet(OUT/"minute_quotes.parquet")
    rows=[]
    for (t,src),df in quotes.groupby(["t","source"]):
        front=m.bar[t+1]
        for h in [5,10,20,60]:
            if t+h>=m.end:continue
            end=m.bar[t+h]
            ok=(end["px"]>0)&(m.bar[t+1:t+h+1]["blocked"]==0).all(0)
            clean=df[df.consistent&ok[df.i.to_numpy()]].copy()
            idx=clean.i.to_numpy()
            final=front["op"][idx]/front["o"][idx]*end["c"][idx]*COST
            for key in ["open","close5","close15","close30","close60","morning","close1430","close",
                        "vwap5","vwap30","vwapday"]:
                sample=clean[key].notna().to_numpy()
                if not sample.any():continue
                flag=clean.picked.to_numpy()[sample]
                ret=final[sample]/clean[key].to_numpy()[sample]-1
                op=final[sample]/clean.open.to_numpy()[sample]-1
                if not flag.any():continue
                rows.append(dict(source=src,date=m.days[t],h=h,price=key,available=int(flag.sum()),
                    total=int((picks(m,t)["discount_q"]&executable(m,t+1)&ok).sum()),market_names=len(ret),
                    open_ret=op[flag].mean(),ret=ret[flag].mean(),delta=(ret[flag]-op[flag]).mean(),
                    win=(ret[flag]>0).mean(),ref=ret.mean(),edge=ret[flag].mean()-ret.mean()))
    result=pd.DataFrame(rows)
    result.to_csv(OUT/"minute_execution.csv",index=False)
    q=result[result.h==20].groupby(["source","price"])
    print(q.agg(events=("date","count"),stocks=("available","sum"),mean=("ret","mean"),
                change=("delta","mean")).round(4).to_string())


if __name__=="__main__":
    m=Market()
    extract(m)
    summarize(m)
