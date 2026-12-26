"""Independent spot checks for forward marks, controls and all non-overlap sequences."""
from events import inputs, PERIODS, HORIZONS, FEE, OUT, pd, np
from triggers import library
import json


def independent(bars,names,symbols,dates,t,h):
    # Evaluate a list of pairs rather than generating year matrices.
    day1=bars[symbols,t+1]
    last=bars[symbols,t+h]
    ceiling=np.array([1.2 if names[i].startswith(("688","689")) or
        (names[i][0]=="3" and dates[j+1]>=pd.Timestamp("2020-08-24")) else 1.1
        for i,j in zip(symbols,t)])
    cap=np.floor(100*day1[:,0]/(1+day1[:,6])*ceiling+.5000001)/100
    ok=(bars[symbols,t,5]>0)&(day1[:,0]>0)&(day1[:,0]<cap-1e-7)&(last[:,1]>0)
    for k in range(1,h+1):
        ok &= bars[symbols,t+k,5]>=0
    cost=day1[ok,0]*(1+FEE)/day1[ok,2]
    mark=last[ok,1]*(1-FEE)/last[ok,2]
    return mark/cost-1


def main():
    names,dates,bars=inputs()
    summ=pd.read_csv(OUT/"summary.csv")
    annual=pd.read_csv(OUT/"coverage.csv")
    detail=pd.read_csv(OUT/"subgroups.csv")
    rng=np.random.default_rng(2230)
    counts=dict(controls=0,price_checks=0,spaced=0,tables=0)
    for row in summ.itertuples():
        period,h=row.period,row.h
        start,stop=PERIODS[period]
        begin=dates.searchsorted(start)
        end=dates.searchsorted(stop,side="right")
        assert pd.Timestamp(row.last)==dates[end-h-1]
        assert row.samples==detail.loc[(detail.period==period)&(detail.h==h)&
                   detail.group.isin(["pullback","breakout","both"]),"samples"].sum()
        assert row.samples+row.missing+row.blocked==int((bars[:,begin:end-h,5]==1).sum())
        eligible=annual.loc[(annual.period==period)&(annual.h==h)]
        slim=[]
        for a in eligible.itertuples():
            part=pd.read_parquet(OUT/"parts"/f"{period}_{h}_{a.year}.parquet",use_threads=False)
            assert len(part)==a.usable and dates[part.t.max()+h]<=pd.Timestamp(stop)
            slim.append(part.loc[part.spaced,["i","t"]])
            if a.year not in {eligible.year.min(),eligible.year.max(),2024}:
                continue
            x=part.iloc[int(rng.integers(len(part)))]
            i,t=int(x.i),int(x.t)
            assert bars[i,t,5]==1
            for ref in ("date","stockyear"):
                if ref=="date":
                    idx=np.arange(len(names))
                    ts=np.full(len(idx),t)
                else:
                    ts=np.arange(dates.searchsorted(a.first),dates.searchsorted(a.last,side="right"))
                    idx=np.full(len(ts),i)
                alt=independent(bars,names,idx,dates,ts,h)
                assert len(alt)==int(x[ref+"_n"])
                assert abs((alt>0).mean()-x[ref+"_win"])<1e-10
                assert abs(alt.mean()-x[ref+"_ret"])<1e-10
                counts["controls"]+=1
            assert abs(independent(bars,names,np.array([i]),dates,np.array([t]),h)[0]-x.net)<1e-10
            # Confirm signal using only data available up to t. Fetch the
            # standalone adjusted panel through the mark and value the return.
            lib=library()
            assert lib.load(names[i],dates[t].date().isoformat())["plan"]["signal"]=="buy"
            panel=next(d for p in lib.panels if (d:=p.day(names[i],dates[t+h])) is not None)
            calc=panel.at[dates[t+h],"close"]*(1-FEE)/(panel.at[dates[t+1],"open"]*(1+FEE))-1
            assert abs(calc-x.net)<1e-6
            counts["price_checks"]+=1
        spaced=pd.concat(slim).sort_values(["i","t"])
        assert (spaced.groupby("i").t.diff().dropna()>=h).all()
        counts["spaced"]+=len(spaced)
        sym=pd.read_csv(OUT/f"{period}_{h}_stocks.csv")
        assert len(sym)==row.stocks and sym.samples.sum()==row.samples and sym.wins.sum()==row.wins
        assert abs(np.average(sym.ret,weights=sym.samples)-row.ret)<1e-10
        counts["tables"]+=1
        print(period,h,flush=True)
    assert set(summ.h)==set(HORIZONS)
    print(counts)
    (OUT/"checks.json").write_text(json.dumps(counts,indent=2),encoding="utf8")


if __name__=="__main__":
    main()
