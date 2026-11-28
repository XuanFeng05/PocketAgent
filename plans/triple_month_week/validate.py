"""Independent pandas aggregation and trade-level verification on canonical and reverse runs."""
from functools import lru_cache

import numpy as np
import pandas as pd

from inputs import J, OUT, loadpan, write


def audit():
    names, dates, pan = loadpan("all")
    loc = {s:i for i,s in enumerate(names)}
    cal = np.loadtxt(J/"all"/"calendar.txt",dtype=str)
    week_starts = cal[:,1].astype(int)
    week_ends = np.flatnonzero(cal[:,2].astype(int))
    month_ends = np.flatnonzero(np.loadtxt(OUT/"month_end.txt",dtype=int))
    completed_month = month_ends.searchsorted(np.arange(len(dates)),side="right")-1
    seed = np.fromfile(OUT/"seed.bin",dtype="<f8").reshape(132,len(names))
    week_key = dates.to_period("W-SUN")
    month_key = dates.to_period("M")

    @lru_cache(maxsize=1024)
    def reference(j):
        f = pd.DataFrame({key:pan[key][j] for key in ["open","high","low","close","volume"]},index=dates)
        actual = f.where(f.volume>0)
        weekly = actual.groupby(week_key).agg({"high":"max","low":"min","volume":"sum","close":"last"})
        valid = weekly.close.notna()
        # The wire excludes the first partial week; seed that gap as missing in the independent series.
        if not np.any(week_key[week_ends]==weekly.index[0]):
            weekly.iloc[0] = np.nan
            valid = weekly.close.notna()
        force = ((weekly.close-weekly.close.shift(1))*weekly.volume).fillna(0.)
        weekly["efi"] = force.groupby((~valid).cumsum()).transform(lambda x:x.ewm(span=2,adjust=False).mean())
        weekly["stop"] = np.minimum(weekly.low,weekly.low.shift(1))
        monthly = np.r_[seed[:,j],actual.close.groupby(month_key).last().to_numpy()[:len(month_ends)]]
        observed = pd.Series(monthly).dropna()
        difference = observed.ewm(span=12,adjust=False).mean()-observed.ewm(span=26,adjust=False).mean()
        hist = difference-difference.ewm(span=9,adjust=False).mean()
        up = hist.diff().gt(0).reindex(range(len(monthly)),fill_value=False).to_numpy()
        good = np.isfinite(monthly)
        two = (good & ~up) & np.r_[False,(good & ~up)[:-1]] & (good.cumsum()>=3)
        indices = 131 + completed_month + 1
        flags = pan["flags"][j]
        mark = f.close.copy()
        mark.iloc[np.flatnonzero(flags==2)] = 0.
        mark = mark.ffill().fillna(0.).to_numpy()
        age = np.empty(len(dates),dtype=int)
        previous = -10000
        for i,x in enumerate(f.close):
            if np.isfinite(x):
                previous=i
            age[i]=i-previous
        return f.to_numpy(),weekly,up[indices],two[indices],good.cumsum()[indices],mark,age

    entry_count = sales = 0
    max_error = 0.
    for stage in ("early","main"):
        for order in ("original","reverse"):
            prefix = OUT/f"{stage}_{order}"
            fills = pd.read_csv(str(prefix)+"_fills.csv")
            curves = pd.read_csv(str(prefix)+"_curves.csv")
            curves = curves[(curves.bps==10)&curves.strategy.str.startswith("month_")]
            for (rule,stress),curve in curves.groupby(["strategy","stress"]):
                groups = {d:g for d,g in fills[(fills.strategy==rule)&(fills.stress==stress)].groupby("date")}
                end = dates.get_loc(curve.date.iloc[-1])
                hold = {}
                cash = 1.
                for day in curve.itertuples():
                    i = dates.get_loc(day.date)
                    if day.date in groups:
                        for fill in groups[day.date].itertuples():
                            j = loc[fill.symbol]
                            raw,w,up,two,count,mark,age = reference(j)
                            if fill.side=="S":
                                units, expected_day, expected_price = hold.pop(j)
                                assert expected_day == i, (fill,dates[expected_day] if expected_day is not None else None)
                                np.testing.assert_allclose(fill.price,expected_price,rtol=1e-10)
                                cash += units*fill.price*.999
                                sales += 1
                                continue
                            assert j not in hold
                            setup = week_starts[i]-1
                            assert setup in week_ends and up[setup] and up[i-1] and count[setup]>=100
                            row = w.loc[week_key[setup]]
                            line,stop = row.high,row.stop
                            assert np.isfinite(stop) and row.efi<0 and raw[setup,4]>0
                            past = raw[setup+1:i]
                            assert (past[:,4]>0).all() and (past[:,1]<=line).all()
                            assert raw[i,4]>0 and raw[i,1]>line
                            np.testing.assert_allclose(fill.price,max(raw[i,0],line),rtol=1e-10)
                            pending = raw[i,2]<=stop
                            expected_day,expected_price = None,None
                            for k in range(i+1,end+1):
                                o,h,l,c,v = raw[k]
                                if not np.isfinite(c):
                                    if pan["flags"][j,k]==2:
                                        expected_day,expected_price=k,0.;break
                                    pending=True
                                    continue
                                locked = bool(stress and v>0 and abs(h-l)<1e-9 and o<mark[k-1]*.953)
                                weak = (rule=="month_full" and not up[k-1]) or (rule=="month_two_weak" and two[k-1])
                                pending = pending or weak
                                if v>0 and not locked:
                                    if pending or o<=stop:
                                        expected_day,expected_price=k,o;break
                                    if l<=stop:
                                        expected_day,expected_price=k,stop;break
                                elif l<=stop:
                                    pending=True
                            hold[j] = (fill.units,expected_day,expected_price)
                            cash -= fill.units*fill.price/.999
                            entry_count += 1
                    assert len(hold)<=5
                    nav = cash
                    for j,(units,expected,_) in hold.items():
                        assert expected is None or expected>i
                        *_,mark,age=reference(j)
                        nav += units*(0 if stress and age[i]>=60 else mark[i])
                    max_error=max(max_error,abs(nav-day.nav),abs(cash-day.cash))
    assert max_error<1e-8
    stats=dict(buys_checked=entry_count,sales_checked=sales,max_nav_or_cash_error=max_error,
               instruments_cached=reference.cache_info().currsize)
    write(OUT/"trade_validation.json",stats)
    print(stats)


if __name__=="__main__":
    audit()
