"""Score identical daily NAV windows and reproduce the earlier weekly/daily controls."""
import numpy as np
import pandas as pd

from inputs import HERE, J, OUT
from summarize import metrics

PERIODS = {
    "early":[("2014–2021","2014-01-01","2021-12-31",8)],
    "main":[("2022–2025","2022-01-01","2025-12-31",4),("2023–2025","2023-01-01","2025-12-31",3),
            ("trailing3","2023-11-28","2026-11-27",3),("2026YTD","2026-01-01","2026-11-27",1),
            ("2022–2026YTD","2022-01-01","2026-11-27",(pd.Timestamp("2026-11-27")-pd.Timestamp("2021-12-31")).days/365.2425)]}


def check_control(tag, data):
    prior = pd.read_csv(J/"low_frequency_extension"/(tag+"_event_curves.csv"))
    prior = prior[prior.account=="shared5"].copy()
    prior["strategy"] = prior.strategy.str.replace("triple_","daily_",regex=False)
    new = data[data.strategy.str.startswith("daily_")]
    pd.testing.assert_frame_equal(prior.reset_index(drop=True),new.reset_index(drop=True),check_exact=True,check_dtype=False)
    return len(new)


def holding_days(log, start, end):
    entries = {}
    days = []
    for r in log.itertuples():
        when = pd.Timestamp(r.date)
        if r.side == "B":
            assert r.symbol not in entries
            entries[r.symbol] = when
        else:
            earlier = entries.pop(r.symbol)
            assert earlier < when
            if start <= r.date <= end:
                days.append((when-earlier).days)
    return float(np.median(days)) if days else np.nan


def main():
    period_rows, annual_rows = [], []
    controls = 0
    for stage in PERIODS:
        for order in (["original","reverse"] + ([str(x) for x in range(1,11)] if stage=="main" else [])):
            name = f"{stage}_{order}"
            data = pd.read_csv(OUT/(name+"_curves.csv"))
            if order in ("original","reverse"):
                controls += check_control(stage + ("_reverse" if order=="reverse" else ""),data)
            fills = pd.read_csv(OUT/(name+"_fills.csv"))
            years = sorted(data.date.str[:4].unique())
            ranges = PERIODS[stage] + [(y,y+"-01-01",y+"-12-31",1) for y in years]
            for keys,group in data.groupby(["strategy","stress","bps"]):
                strategy, stress, cost = keys
                assert group.date.is_monotonic_increasing and not group.date.duplicated().any()
                annual_compound = 1.
                log = fills[(fills.strategy==strategy)&(fills.stress==stress)]
                for label, start, end, length in ranges:
                    g = group[group.date.between(start,end)]
                    prior = group.loc[group.date < start,"nav"]
                    base = prior.iloc[-1] if len(prior) else 1.
                    m = metrics(g,base,length)
                    if label in ["2026","2026YTD"]:
                        m.update(cagr=None,target=None)
                    if label in years:
                        annual_compound *= 1 + m["total_return"]
                    row = dict(strategy=strategy,order=order,stress=stress,bps=cost,period=label,
                               trade_days=int((g.fills>0).sum()),**m)
                    if label in ["2014–2021","2022–2025"] and cost==10 and stress==0:
                        row["median_closed_days"]=holding_days(log,start,end)
                    (annual_rows if label in years else period_rows).append(row)
                np.testing.assert_allclose(annual_compound,group.nav.iloc[-1],rtol=1e-11)
    s = pd.DataFrame(period_rows)
    s.to_csv(HERE/"period_results.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(annual_rows).to_csv(HERE/"annual_results.csv",index=False,encoding="utf-8-sig")
    print("Original control rows:",controls)
    q=s[(s.period=="2022–2025")&(s.stress==0)&(s.bps==10)]
    print(q[q.order=="original"][["strategy","cagr","total_return","mdd","closed","win_rate","trade_days","median_closed_days","avg_exposure"]].round(4).to_string(index=False))
    print("Random median, min and max")
    print(q[q.order.str.isdigit()].groupby("strategy")[["cagr","mdd","closed"]].agg(["median","min","max"]).round(4).to_string())
    print("target hits",s[s.target.eq(True)].groupby(["strategy","period","bps","stress"]).size().to_string())


if __name__=="__main__":
    main()
