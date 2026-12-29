"""Summaries use one vote per signal, with random controls matched to each vote."""
from events import OUT, PERIODS, HORIZONS, COST, np, pd


def describe(e):
    net=e.net.to_numpy()
    win=(net>0)
    out=dict(samples=len(e),stocks=e.i.nunique(),days=e.t.nunique(),wins=int(win.sum()),
             win=win.mean(),ret=net.mean(),median=np.median(net),
             gross_win=(net>COST-1).mean(),gross_ret=(net.mean()+1)/COST-1,
             gap=e.gap.mean(),same_close=e.same_close.mean())
    for ref in ("date","stockyear","trend"):
        for key in ("ret","win","gross_win"):
            col=ref+"_"+key
            if col in e:
                out[col]=e[col].mean()
                out["delta_"+col]=out[key]-out[col]
        if ref+"_ret" in out:
            out[ref+"_gross_ret"]=(out[ref+"_ret"]+1)/COST-1
    return out


def blocks(e,h):
    """Descriptive 95% moving-block resampling intervals for event-weighted differences.
    Days carry all matched cross-sectional observations together, including zero-event days.
    Keep random-set expectations fixed within each record.
    """
    day=e.t.to_numpy()-e.t.min()
    arrays = {"n":np.ones(len(e),dtype=float)}
    for ref in ("date","stockyear","trend"):
        arrays[ref+"_ret"]=e.net-e[ref+"_ret"]
        arrays[ref+"_win"]=(e.net>0)-e[ref+"_win"]
    sums=np.stack([np.bincount(day,weights=v) for v in arrays.values()],axis=1)
    n=len(sums)
    size=120
    rng=np.random.default_rng(602110+h)
    cs=np.vstack([np.zeros(len(arrays)),np.cumsum(np.vstack([sums,sums[:size]]),axis=0)])
    starts=rng.integers(0,n,(3000,(n+size-1)//size))
    lengths=np.minimum(size,n-size*np.arange(starts.shape[1]))
    total=(cs[starts+lengths]-cs[starts]).sum(axis=1)
    delta=total[:,1:]/total[:,0:1]
    result={}
    for label,(lo,hi) in zip(list(arrays)[1:],np.quantile(delta,[.025,.975],axis=0).T):
        result[label+"_lo"]=lo
        result[label+"_hi"]=hi
    return result


def main():
    coverage=pd.read_csv(OUT/"coverage.csv")
    symbols=pd.read_csv(OUT/"symbols.csv").symbol.to_numpy()
    main_rows, subgroups, yearly, cis, triggers=[],[],[],[],[]
    for period in PERIODS:
        for h in HORIZONS:
            c=coverage[(coverage.period==period)&(coverage.h==h)]
            prefix=dict(period=period,h=h)
            parts=[]
            for yr in c.year:
                v=pd.read_parquet(OUT/"parts"/f"{period}_{h}_{yr}.parquet",use_threads=False)
                yearly.append(dict(**prefix,year=yr,**describe(v)))
                for k,group in enumerate(("pullback","breakout","both"),start=1):
                    triggers.append(dict(**prefix,year=yr,group=group,**describe(v[v.kind==k])))
                parts.append(v)
            e=pd.concat(parts,ignore_index=True)
            del parts
            assert len(e)==c.usable.sum()
            main_rows.append(dict(**prefix,**describe(e),last=c["last"].max(),pool=c.random_pool.sum(),
                                  uniform_win=c.random_wins.sum()/c.random_pool.sum(),
                                  uniform_ret=c.random_sum.sum()/c.random_pool.sum(),
                                  blocked=c.blocked.sum(),missing=c.missing.sum()))
            cis.append(dict(**prefix,**blocks(e,h)))
            for label,mask in [("pullback",e.kind==1),("breakout",e.kind==2),("both",e.kind==3),
                               ("nonoverlap",e.spaced),("complete",e.clean)]:
                subset=e.loc[mask]
                if label=="complete":
                    subset=subset.copy()
                    for ref in ("date","stockyear"):
                        for k in ("win","ret"):
                            subset[ref+"_"+k]=subset["clean_"+ref+"_"+k]
                    subset=subset.drop(columns=["trend_win","trend_ret","trend_gross_win","stockyear_gross_win","date_gross_win"])
                subgroups.append(dict(**prefix,group=label,**describe(subset)))
            del subset
            sym=e.assign(win=e.net>0).groupby("i").agg(samples=("i","size"),wins=("win","sum"),
                    win=("win","mean"),ret=("net","mean"),date_win=("date_win","mean"),
                    date_ret=("date_ret","mean"),stockyear_win=("stockyear_win","mean"),
                    stockyear_ret=("stockyear_ret","mean"))
            sym.insert(0,"symbol",symbols[sym.index])
            sym.to_csv(OUT/f"{period}_{h}_stocks.csv",index=False)
            del e
            print(period,h,flush=True)
    for label,rows in [("summary",main_rows),("subgroups",subgroups),("yearly",yearly),
                       ("intervals",cis),("types_by_year",triggers)]:
        pd.DataFrame(rows).to_csv(OUT/(label+".csv"),index=False)


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from app_layer.research_storage import study_command

    with study_command(OUT):
        main()
