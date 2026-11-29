"""Compare holiday price moves to the same execution interval on ordinary dates in the same year."""
from datetime import timedelta

import numpy as np
import pandas as pd

from study import BASE, HERE, OUT
from old_data import load


def main():
    symbols, dates, prices = load(BASE / "lifetime")
    signals = pd.read_csv(OUT / "gap_schedule_lifetime.txt", sep=" ")
    assert list(pd.to_datetime(signals.date)) == list(dates)
    vol = prices["volume"]
    warm = np.full(len(symbols), len(dates))
    for j in range(len(symbols)):
        traded = np.flatnonzero(vol[j] > 0)
        if len(traded) >= 100:
            warm[j] = traded[99]
    episodes = []
    for i in np.flatnonzero(signals.spring == 1):
        episodes.append(("cny_last_session", i - 1, 1, "close"))
    for i in np.flatnonzero(signals.national_gap == -1):
        episodes.append(("national_last_and_gap", i, 2, "open"))
    events = []
    comparisons = []
    random = np.random.default_rng(43187)
    fees = .999 / 1.001
    for leg, terminal, offset, field in episodes:
        day = dates[terminal]
        if day.year < 1997 or terminal < offset:
            continue
        def net(i):
            start = i - offset
            available = (warm < start) & (vol[:,start] > 0) & (vol[:,i] > 0)
            v = prices[field][available,i] / prices["close"][available,start] * fees - 1
            return len(v), float(np.median(v))
        n, actual = net(terminal)
        # Match weekday, trading-session span, calendar year and part of year.
        # Long closures are the treatment. Ordinary dates can contain a weekend.
        same_weekday = (dates.year == day.year) & (dates.dayofweek == day.dayofweek)
        pool = []
        for k in np.flatnonzero(same_weekday):
            if k < offset or abs(k - terminal) <= 5 or abs((day - dates[k]).days) > 100:
                continue
            if dates[k] - dates[k-offset] > timedelta(days=offset+2):
                continue
            # Do not use any other studied holiday dates as ordinary controls.
            if any(abs(k - e[1]) <= 5 for e in episodes):
                continue
            count, median = net(k)
            if count >= 100:
                pool.append(median)
        if n < 100 or not pool:
            continue
        events.append(dict(leg=leg,year=day.year,entry=str(dates[terminal-offset].date()),
                           exit=str(day.date()),quoted_at_both_ends=n,median=actual,
                           controls=len(pool),control_median=np.median(pool)))
        comparisons.append((leg, day.year, actual, np.array(pool)))
    for leg in sorted({r[0] for r in comparisons}):
        assert any(r[0] == leg and r[1] == 2026 for r in comparisons)
    out = []
    for leg in sorted({r[0] for r in comparisons}):
        for first, last in [(1997,2025),(1997,2013),(2014,2025),(2022,2025),(2026,2026)]:
            available = [r for r in comparisons if r[0] == leg and first <= r[1] <= last]
            if not available:
                continue
            actual = np.array([r[2] for r in available])
            paths = np.stack([random.choice(r[3], size=10000) for r in available]).mean(axis=0)
            out.append(dict(leg=leg,first=first,last=last,years=len(actual),
                            years_positive=int((actual>0).sum()),mean_of_year_medians=actual.mean(),
                            median_of_year_medians=np.median(actual),control_p05=np.quantile(paths,.05),
                            control_median=np.median(paths),control_p95=np.quantile(paths,.95),
                            weakest_year=available[actual.argmin()][1],weakest_median=actual.min()))
    pd.DataFrame(events).to_csv(HERE/"matched_events.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(out).to_csv(HERE/"matched_summary.csv", index=False, encoding="utf-8-sig")
    print(pd.DataFrame(out).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
