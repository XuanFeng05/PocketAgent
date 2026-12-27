"""Matched local minute check for price exits. No remote quotes or automatic updates."""
import pyarrow.parquet as pq
from tape import OUT,np,pd,Market,ENTRY,COST
from evaluate import Ledger
from rules import LOOKUP
from bar_audit import one
from archive import ROOT
from minutes import MINUTES,FIELDS


def extract(s):
    data=ROOT/"runtime_layer"
    manifest=pd.read_csv(ENTRY.parent/"all_ashare_20261129/universe.csv")
    tdx={r.symbol:data/"tdx_data"/r.source for r in manifest.itertuples()}
    pool={p.parent.name.replace("_","."):p for p in (data/"data/market_parts").glob("bucket=*/*/5min_none.parquet")}
    date_grid=pd.to_datetime(s.t["dates"].ravel()).to_numpy().reshape(-1,20)
    records=[]
    for sym,f in s.y[(s.y.date>="2020-01-01")&s.active].groupby("symbol"):
        wanted={date_grid[s.e[j],t]:(j,t) for j in f.index for t in range(1,20)}
        available=set()
        for src,file in [("tdx",tdx[sym].with_name("5min_none.parquet")),("paired",pool.get(sym))]:
            if file is None or not file.is_file():continue
            raw=pq.ParquetFile(file).read(columns=FIELDS,use_threads=False).to_pandas().set_index("datetime").sort_index()
            if raw.empty:continue
            for d,(j,t) in wanted.items():
                if (j,t) in available or not s.t["quoted"][t,j]:continue
                lo,hi=raw.index.searchsorted([d,d+np.timedelta64(1,"D")])
                if hi-lo!=48:continue
                day=raw.iloc[lo:hi]
                if not np.array_equal((day.index.hour*60+day.index.minute).to_numpy(),MINUTES):continue
                vals=day.to_numpy(dtype=float)
                prices=vals[:,:4]
                if not np.isfinite(prices).all() or (prices<=0).any() or (vals[:,5]<0).any():continue
                if (prices[:,1]<prices[:,[0,2,3]].max(axis=1)-1e-6).any() or (prices[:,2]>prices[:,[0,1,3]].min(axis=1)+1e-6).any():continue
                op,h,l,c=prices.T
                agg=np.array([op[0],h.max(),l.min(),c[-1]])
                expected=np.array([s.t[x][t,j] for x in "ohlc"])/s.t["rawscale"][t,j]
                if not np.allclose(agg,expected,atol=.001,rtol=0):continue
                available.add((j,t))
                records.append(dict(index=j,t=t,date=str(d)[:10],symbol=sym,source=src,values=prices*s.t["rawscale"][t,j]))
    assert len(records)>0
    book=pd.DataFrame([{k:v for k,v in r.items() if k!="values"} for r in records])
    book.to_csv(OUT/"minute_days.csv",index=False)
    np.save(OUT/"minutes.npy",np.array([r["values"] for r in records]))
    print("verified daily OHLC using 48 bars",len(records),flush=True)


def check(s):
    book=pd.read_csv(OUT/"minute_days.csv")
    tape=np.load(OUT/"minutes.npy")
    groups={}
    for item,values in zip(book.itertuples(),tape):
        groups.setdefault(item.index,{})[item.t]=values
    rows=[]
    keys=["tp10","sl10","box15_10","box10_15","box20_10","tr10_8","tr20_3","trailstop10_8",
          "trailstop15_8","atr1_25","userATR","be10","prior10_8"]
    for key in keys:
        rule=LOOKUP[key]
        for j,minutes in groups.items():
            # No hybrid cases: require every quoted sell session in the 20-day
            # interval to have an independently reconciled 48-bar sequence.
            if len(minutes)!=19:continue
            d1,p1,_=one(rule,s.t,j,True)
            d2,p2,_=one(rule,s.t,j,False)
            a1,q1,_=one(rule,s.t,j,True,minutes)
            a2,q2,_=one(rule,s.t,j,False,minutes)
            rows.append(dict(index=j,date=s.y.date.iat[j],rule=key,days=len(minutes),baseline=s.base[j],
                daily_lo=p1*COST-1,daily_hi=p2*COST-1,minute_lo=q1*COST-1,minute_hi=q2*COST-1,
                daily_span=abs(p1-p2)*COST,minute_span=abs(q1-q2)*COST,
                ambiguous_d=int(abs(p1-p2)>1.e-7 or d1!=d2),
                ambiguous_m=int(abs(q1-q2)>1.e-7 or a1!=a2)))
    if not rows:raise ValueError("No complete minute histories")
    df=pd.DataFrame(rows)
    df.to_parquet(OUT/"minute_exit.parquet",index=False)
    g=df.groupby(["rule","date"])
    x=g.mean(numeric_only=True)
    x["n"]=g.size()
    x.reset_index().to_csv(OUT/"minute_windows.csv",index=False)
    sums=x.groupby("rule").mean(numeric_only=True)
    sums["n"]=df.groupby("rule").size()
    sums["events"]=g.size().groupby("rule").size()
    sums.reset_index().to_csv(OUT/"minute_summary.csv",index=False)
    print(sums[["n","events","baseline","daily_lo","daily_hi","minute_lo","minute_hi"]].round(4))


if __name__=="__main__":
    s=Ledger()
    extract(s)
    check(s)
