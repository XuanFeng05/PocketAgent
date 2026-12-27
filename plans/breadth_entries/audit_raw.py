"""Independent causal revaluation from the on-disk unadjusted source and corporate actions.

Only actions through a given bar contribute to its basis. The fast research batch uses
the opposite normalization. Agreement checks that a future action does not alter membership.
"""
import hashlib
import json
import sys
from archive import ROOT,OUT,WALLET,Market,np,pd,library
from session_limits import guard
import pyarrow.parquet as pq
import time


def frames(sym,raw,events,short,fall,cal):
    # Short-panel names were already isolated at the beginning of the modern period.
    for k in range(1+int(short)):
        start=20100101 if k else 19940101
        stop=20110101 if short and not k else 20261128
        begin=pd.Timestamp("2011" if k else "1994")
        ix=raw.index
        stamp=ix.year*10000+ix.month*100+ix.day
        rates=np.ones(len(raw))
        for a in events:
            if a.date<start or a.date>=stop:continue
            i=stamp.searchsorted(a.date)
            if not 0<i<len(raw):continue
            if a.category!=1:
                stop=a.date
                break
            last=raw.close.iloc[i-1]
            factor=(10*last-a.cash+a.rights*a.rights_price)/(10+a.bonus+a.rights)/last
            if factor<=0 or not np.isfinite(factor) or min(a.cash,a.bonus,a.rights,a.rights_price)<0:
                stop=a.date
                break
            rates[i]*=factor
        keep=(ix>=begin)&(stamp<stop)&(raw.volume>0)&ix.isin(cal)
        sub=raw.loc[keep].copy()
        if not sub.empty:
            # Forward-only price series in historical units.
            basis=rates.cumprod()[keep]
            v=sub[["open","high","low","close"]].to_numpy()/basis[:,None]
            yield sub,v,"tdx"
    if fall:
        # Explicit exception. Retain the paired local backup on its own basis.
        path=library().fallback[sym]
        p=pq.ParquetFile(path).read().to_pandas().set_index("datetime")
        q=pq.ParquetFile(path.with_name("daily_none.parquet")).read().to_pandas().set_index("datetime")
        p=p[p.volume>0]
        h=q.reindex(p.index).copy()
        h.volume=p.volume
        yield h,p[["open","high","low","close"]].to_numpy(),"backup"


def indicators(ohlc,sub,calendar,week,need):
    x,h,l,c=ohlc.T
    # Infer the last market session of each completed week independently.
    pos=calendar.get_indexer(sub.index)
    assert (pos>=0).all()
    wk=week[pos]
    full=(np.bincount(wk,minlength=len(need))==need)[wk]
    at_end=np.ones(len(pos),bool)
    sel=pos+1<len(week)
    at_end[sel]=(wk[sel]!=week[pos[sel]+1])
    ready=np.cumsum(full&at_end)>=27
    prev=np.r_[c[0],c[:-1]]
    tr=np.maximum(h,prev)-np.minimum(l,prev)
    # Separate recurrences, independent of the presentation or batch technical functions.
    ema=np.empty(len(c));ema[0]=c[0]
    atr=np.full(len(c),np.nan)
    if len(c)>=14:atr[13]=tr[:14].mean()
    for i in range(1,len(c)):
        ema[i]=ema[i-1]+2*(c[i]-ema[i-1])/27
        if i>=14:atr[i]=atr[i-1]+(tr[i]-atr[i-1])/14
    ready &= (h>l)&(atr>0)
    d=c/ema-1
    b=ready&(d<-.10)
    a=ready&(c<ema-3*atr)
    p=sub.close.to_numpy()
    v=sub.volume
    flow=(sub.close*v).rolling(20).mean().to_numpy()
    vol_ok=(v<=v.shift().rolling(59).max())&(v<3*v.shift().rolling(20).mean())
    pool=b&(p>=2)&(flow>=3e7)&vol_ok.to_numpy()
    return ready,b,a,pool,d


def check():
    guard()
    source=ROOT/"runtime_layer/reports/all_ashare_20261129"
    version=pd.read_csv(WALLET/"sources.csv").set_index("symbol")
    manifest=pd.read_csv(source/"universe.csv")
    events=pd.read_parquet(source/"market_actions.parquet")
    events=events[events.category.isin([1,11,12,13,14,15])].sort_values("date",kind="stable")
    look={k:list(v.itertuples()) for k,v in events.groupby("symbol")}
    m=Market()
    cal=library().panels[0].dates
    week=pd.factorize(cal.to_period("W-FRI"))[0]
    need=np.bincount(week)
    extended="--all" in sys.argv
    prefix="all_" if extended else ""
    members=pd.read_csv(OUT/("members_all.csv" if extended else "members.csv"))
    if not extended:members["h"]=20
    named={k:v for k,v in members.groupby("symbol")}
    z=members.drop_duplicates("date")
    by_date={d:[] for d in z.date}
    calendar_set=pd.DatetimeIndex(pd.to_datetime(z.date))
    records=[]
    freq=np.zeros((m.end,3),dtype=int)
    checks=[];start=time.time()
    for j,r in enumerate(manifest.itertuples()):
        if j%100==0:guard()
        assert r.symbol==m.names[j]
        file=ROOT/"runtime_layer/tdx_data"/r.source
        assert hashlib.sha256(file.read_bytes()).hexdigest()==r.file_sha256
        raw=pq.ParquetFile(file).read(columns=["datetime","open","high","low","close","volume"]).to_pandas()
        raw=raw.sort_values("datetime").set_index("datetime")
        item=version.loc[r.symbol]
        pending=named.get(r.symbol)
        independent={}
        for sub,adj,route in frames(r.symbol,raw,look.get(r.symbol,[]),item.shorter,item.fallback,cal):
            ready,b,a,pool,d=indicators(adj,sub,cal,week,need)
            ids=m.dates.get_indexer(sub.index)
            use=ids>=0
            # The fallback is only used after the first blocked date.
            if route=="backup":
                blocked=m.dates[m.bar[m.cut:,j]["blocked"].argmax()+m.cut]
                use &= sub.index>blocked
            freq[ids[use]]+=np.column_stack((ready,b,a))[use]
            tocheck=np.flatnonzero(pool&use&sub.index.isin(calendar_set))
            for i in tocheck:
                date=m.days[ids[i]]
                by_date[date].append((j,r.symbol,float(np.float32(d[i]))))
            if pending is None:continue
            for row in pending.itertuples():
                signal=pd.Timestamp(row.date)
                if signal not in sub.index:continue
                day=sub.index.get_loc(signal)
                if not use[day]:continue
                entry=pd.Timestamp(row.entry); mark=pd.Timestamp(row.mark)
                actual=None
                if entry not in sub.index or entry not in raw.index:
                    state="unfilled"
                else:
                    i=sub.index.get_loc(entry)
                    ratio=sub.open.iloc[i]/adj[i,0]
                    cap=1.2 if (r.symbol.startswith(("688","689")) or
                        r.symbol.startswith("3") and row.entry>="2020-08-24") else 1.1
                    limit=np.floor(100*cap*adj[day,3]*ratio+.5000001)/100
                    if sub.open.iloc[i]>=limit-1e-7:
                        state="unfilled"
                    elif mark not in sub.index:
                        state="unpriced"
                    else:
                        state="priced"
                        actual=adj[sub.index.get_loc(mark),3]/adj[i,0]*(.999/1.001)-1
                independent[(row.date,row.h)]=(state,actual,route)
        if pending is not None:
            for row in pending.itertuples():
                status,ret,route=independent.get((row.date,row.h),("missing",None,"missing"))
                records.append(dict(symbol=r.symbol,date=row.date,h=row.h,route=route,status=status,expected=row.status,
                    err=abs(row.ret-ret) if status=="priced" and row.status=="priced" else 0))
        if (j+1)%500==0:print(j+1,round(time.time()-start,1),len(records),flush=True)
    f=pd.read_csv(OUT/"calendar.csv")
    other=np.column_stack([f.n,(f.b*f.n).round(),(f.a*f.n).round()]).astype(int)
    diff=freq-other
    confirmation=(freq[:,1]*5>=freq[:,0])&(freq[:,2]*10>=freq[:,0])
    original=(other[:,1]*5>=other[:,0])&(other[:,2]*10>=other[:,0])
    df=pd.DataFrame(records)
    for day,pool in by_date.items():
        ranking=sorted(pool,key=lambda x:(x[2],x[0]))
        names=[sym for _,sym,d in ranking[:(len(pool)+4)//5]]
        actual=members.loc[members.date==day].sort_values("rank").symbol.drop_duplicates().tolist()
        checks.append(dict(date=day,count=len(pool),picks=len(names),different=len(set(names)^set(actual)),
                           rank_agreement=names==actual))
    pick=pd.DataFrame(checks)
    df.to_csv(OUT/(prefix+"raw_audit_records.csv"),index=False)
    pick.to_csv(OUT/(prefix+"raw_audit_dates.csv"),index=False)
    changes=pd.DataFrame(diff,columns=["dn","db","da"]).assign(date=m.days)
    changes.loc[(diff!=0).any(1)].to_csv(OUT/(prefix+"raw_audit_breadth.csv"),index=False)
    summary=dict(raw_files=len(manifest),dates=m.end,count_differences=int((diff!=0).any(1).sum()),
        gate_changes=int((confirmation!=original).sum()),events=len(pick),
        changed_lists=int((pick.different>0).sum()),rank_changes=int((~pick.rank_agreement).sum()),
        cases=len(df),backup_cases=int(df.route.eq("backup").sum()),status_differences=int((df.status!=df.expected).sum()),
        max_return_diff=float(df.err.max()))
    print(summary)
    (OUT/(prefix+"raw_audit.json")).write_text(json.dumps(summary,indent=2),encoding="utf8")
    assert len(df)==len(members) and np.isfinite(df.err).all()
    assert not summary["gate_changes"] and not summary["changed_lists"]
    assert not summary["status_differences"] and summary["max_return_diff"]<1e-6


if __name__=="__main__":
    check()
