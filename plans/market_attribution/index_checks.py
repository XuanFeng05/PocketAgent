"""Same dated price-index shadows from the local installation. Not instrument executions."""
from timing_data import *
from attribution import weights
import pyarrow.parquet as pq
INDEX={"000001_SH":"上证综指","399001_SZ":"深证成指","399006_SZ":"创业板指",
       "000300_SH":"沪深300","000905_SH":"中证500","000852_SH":"中证1000"}


def get_indices(q):
    root=OUT.parents[1]/"tdx_data"/"market_parts"
    files={}
    for bucket in root.iterdir():
        if not bucket.name.startswith("bucket="):continue
        for sym in set(os.listdir(bucket))&set(INDEX):
            file=bucket/sym/"daily_none.parquet"
            if file.exists():files[sym]=file
    time_axis=pd.DatetimeIndex(q.days)
    result={};report=[]
    for sym,name in INDEX.items():
        if sym not in files:continue
        df=pq.ParquetFile(files[sym]).read(columns="datetime open high low close".split(),use_threads=False).to_pandas()
        assert df.datetime.is_unique
        quotes=df.set_index("datetime").sort_index()
        a=quotes.reindex(time_axis)
        valid=(a>0).all(axis=1)&(a.high>=a[["open","close","low"]].max(axis=1))&(a.low<=a[["open","close","high"]].min(axis=1))
        report.append(dict(symbol=sym,name=name,rows=len(df),start=str(quotes.index.min().date()),
                  end=str(quotes.index.max().date()),unmatched=int((~valid.iloc[q.span("test")[0]:]).sum())))
        a.loc[~valid]=np.nan
        result[sym]=a
    save(pd.DataFrame(report),"index_coverage")
    return result


def run():
    q=Study();indices=get_indices(q)
    d=pd.read_parquet(OUT/"attributed.parquet")
    scores=[];details=[]
    for code,a in indices.items():
        o=a.open.to_numpy();c=a.close.to_numpy()
        for (p,s),f in d.groupby(["period","side"]):
            yy=np.where(f.clock.to_numpy()>0,o[f.mark],c[f.mark])/o[f.entry]
            obs=np.isfinite(yy)
            z=f[obs]
            if not len(z):continue
            benchmark=profit(s,yy[obs])
            for weight in ["date","trade","wave"]:
                w=weights(z.signal.to_numpy(),weight)
                total=np.average(z.net,weights=w);b=np.average(benchmark,weights=w)
                scores.append(dict(period=p,weight=weight,symbol=code,name=INDEX[code],side=s,covered=len(z),
                         coverage=obs.mean(),raw=np.average(yy[obs]-1,weights=w),net=b,
                         strategy=total,edge=total-b,share=b/total if total>.001 else np.nan))
            if p=="test" and s==1:
                details.append(pd.DataFrame(dict(signal=z.signal,id=z.id,symbol=code,net=benchmark,raw=yy[obs]-1)))
    save(pd.DataFrame(scores),"indices")
    if details:pd.concat(details,ignore_index=True).to_parquet(OUT/"index_pairs.parquet",index=False)
    print(pd.DataFrame(scores).query("period=='test' and side==1 and weight=='trade'")[
         "name covered coverage raw net strategy edge share".split()].round(5).to_string(index=False))


if __name__=="__main__":run()
