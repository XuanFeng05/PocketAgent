"""A coverage-limited execution check on existing five-minute files. No quote requests."""
from guard_data import *
import pyarrow.parquet as pq

DEST=OUT/"minutes"
SLOTS=np.r_[np.arange(575,691,5),np.arange(785,901,5)]
FIELDS=["datetime","open","high","low","close","volume"]
STEPS=[0,5,11,23,29,41,45,46,47]  # 09:35 ... 14:55 ... 15:00


def five(path):
    if not path or not path.is_file():return None
    a=pq.ParquetFile(path).read(columns=FIELDS,use_threads=False).to_pandas().sort_values("datetime")
    if a.empty:return None
    d=pd.DatetimeIndex(a.datetime)
    return (d.normalize().to_numpy(),np.asarray(d.hour*60+d.minute),a[FIELDS[1:]].to_numpy(float))


def on_day(record,day,daily,expected):
    if record is None:return "missing",None
    days,stamps,prices=record
    i,j=np.searchsorted(days,[day,day+np.timedelta64(1,'D')])
    if j==i:return "outside",None
    if j-i!=48 or not np.array_equal(stamps[i:j],SLOTS):return "partial",None
    arr=prices[i:j]
    if not np.isfinite(arr).all() or (arr[:,:4]<=0).any() or (arr[:,4]<0).any():return "invalid",None
    if (arr[:,1]<arr[:,[0,2,3]].max(1)-1.e-6).any() or (arr[:,2]>arr[:,[0,1,3]].min(1)+1.e-6).any():return "invalid",None
    o,h,l,c,v=arr.T
    agg=np.array([o[0],h.max(),l.min(),c[-1]])
    if not np.allclose(agg,daily[:4],atol=.001,rtol=0):return "ohlc_mismatch",None
    if not np.allclose(agg/agg[0],expected/expected[0],atol=2.e-6,rtol=0):return "scale_mismatch",None
    if not np.isclose(v.sum(),daily[-1],rtol=.002,atol=100):return "volume_mismatch",None
    if not np.all(v[STEPS]>0):return "no_trade",None
    return "complete",arr


def selected(m,d,f):
    # Preselect equal numbers within each signal-date/board using no later returns.
    treatment=((f.vol>=3)&(f.clv<.5)&~d.initial).to_numpy()
    ok=~d.initial.to_numpy()
    rng=np.random.default_rng(61490)
    table=pd.DataFrame(dict(t=d.signal,board=f.board,case=treatment,allowed=ok))
    pair_id=np.full(len(d),-1,int);cursor=0
    for _,g in table[ok].groupby(["t","board"]):
        left=g.index[g.case].to_numpy();right=g.index[~g.case].to_numpy()
        n=min(len(left),len(right))
        if n:
            slot=np.arange(cursor,cursor+n);cursor+=n
            pair_id[rng.choice(left,n,replace=False)]=slot
            pair_id[rng.choice(right,n,replace=False)]=slot
    return pd.DataFrame(dict(i=d.index,s=d.s,day=d.sold,signal=d.signal,case=treatment,pair=pair_id,
                             symbol=m.symbol[d.s.to_numpy()]))[treatment|(pair_id>=0)].copy()


def run():
    m=Market();d=pd.read_parquet(OUT/"full_base.parquet");f=pd.read_parquet(OUT/"full_features.parquet")
    eligible=selected(m,d,f);source=ROOT/"runtime_layer"
    meta=pd.read_csv(OUT.parent/"all_ashare_20261129/universe.csv")
    base=source/"tdx_data"
    files={r.symbol:base/r.source for r in meta.itertuples()}
    fallback={p.parent.name.replace("_","."):p for p in (source/"data/market_parts").glob("bucket=*/*/5min_none.parquet")}
    rows=[];tm=time.monotonic()
    for j,(sym,g) in enumerate(eligible.groupby("symbol")):
        raw=files[sym]
        assert raw.resolve().is_relative_to(base.resolve())
        main=five(raw.with_name("5min_none.parquet"))
        aux=five(fallback.get(sym))
        daily=None
        if main or aux:
            daily=pq.ParquetFile(raw).read(columns=FIELDS,use_threads=False).to_pandas().set_index('datetime')
        for e in g.itertuples():
            t=e.day;s=e.s;date=str(m.days[t])
            row=dict(i=e.i,s=s,symbol=sym,day=t,date=date,signal=m.days[e.signal],pair=e.pair,case=e.case,
                     year=int(m.years[t]),clock_free=bool(m.flag[t,s]&SELL_C),state="missing",source="none")
            if daily is None:rows.append(row);continue
            stamp=pd.Timestamp(date)
            if stamp not in daily.index:row["state"]="missing_raw";rows.append(row);continue
            raw_bar=daily.loc[stamp].to_numpy(float)
            expected=np.array([m.o[t,s],m.high(t,s),m.low(t,s),m.c[t,s]])
            for vendor,tape in [("tdx",main),("other_local",aux)]:
                status,values=on_day(tape,np.datetime64(date),raw_bar,expected)
                if status=="complete":
                    row["state"]=status;row["source"]=vendor
                    for k in STEPS:
                        name=f"m{SLOTS[k]//60:02d}{SLOTS[k]%60:02d}"
                        row[name]=float(values[k,3]/values[0,0]-1)
                    row["last5"]=float(values[-1,3]/values[-2,3]-1)
                    row["last5_vol"]=float(values[-1,4]/values[:,4].sum())
                    row["open"]=float(values[0,0]);row["end"]=float(values[-1,3])
                    break
                if status!="missing" and (status!="outside" or row["state"]=="missing"):row["state"]=status
            rows.append(row)
        if j%600==0:print("sampled symbols",j,"seconds",round(time.monotonic()-tm,1),flush=True)
    tape=pd.DataFrame(rows);save(tape,"minutes/observations")
    coverage=tape.groupby(["case","year","state"]).size().rename("n").reset_index()
    save(coverage,"minutes/coverage")
    complete=tape[tape.state=='complete']
    good=complete[complete.case].copy()
    assert len(good)<=tape.case.sum()
    if good.empty:
        save(pd.DataFrame(columns=["sample","clock","n","stocks","first","last","days","free",
                                     "avg","median","win","by_date","lo","hi"]),"minutes/measure")
        print("No valid local 5-minute sessions. Coverage only.")
        return
    paired=complete[complete.pair>=0].groupby("pair").filter(lambda x:len(x)==2 and x.day.nunique()==1)
    print("complete",len(good),"candidate",int(tape.case.sum()),"pairs",len(paired)//2)
    results=[]
    for label,table in [("eligible",good),("sellable",good[good.clock_free]),
                  ("post2018",good[good.date>="2018-08-20"]),
                  ("paired",paired[paired.case]),("controls",paired[~paired.case]),
                  *[(str(y),a)for y,a in good.groupby("year")]]:
        if table.empty:continue
        for field in [f"m{SLOTS[i]//60:02d}{SLOTS[i]%60:02d}" for i in STEPS]+["last5"]:
            v=table[field]
            arr=np.full(m.n-m.c0,np.nan)
            day=v.groupby(table.day).mean()
            arr[day.index.to_numpy()-m.c0]=day.to_numpy()
            ci=hac(arr,20)
            results.append(dict(sample=label,clock=field,n=len(v),stocks=table.symbol.nunique(),
                     first=table.date.min(),last=table.date.max(),days=table.day.nunique(),
                     free=table.clock_free.sum(),avg=v.mean(),median=v.median(),win=(v>1.e-10).mean(),
                     by_date=ci["diff"],lo=ci["lo"],hi=ci["hi"]))
    ans=pd.DataFrame(results);save(ans,"minutes/measure")
    print(ans[ans["sample"]=="eligible"][["clock","n","first","last","days","avg","median","win","by_date","lo","hi"]].round(5).to_string(index=False))


if __name__=="__main__":
    with study_command(DEST):run()
