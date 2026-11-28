"""Account and yearly summaries from saved daily curves. No signal fitting."""
from pathlib import Path

import numpy as np
import pandas as pd

from inputs import OUT
from summarize import metrics

HERE = Path(__file__).resolve().parent
LABEL = {"cash":"现金","etf_hold":"沪深300 ETF 持有","liquid_equal":"流动性池等权",
         "etf_trend":"沪深300 ETF 十月均线","low_beta":"季度低贝塔",
         "momentum_top":"跳月动量前20","momentum_decile":"跳月动量强势组分散取20",
         "reversal":"上月跌幅组分散取20","channel":"月线通道突破"}


def window(frame, start, end, years, ytd=False):
    part = frame[frame.date.between(start, end)]
    prior = frame.loc[frame.date < start, "nav"]
    base = prior.iloc[-1] if len(prior) else 1.
    result = metrics(part, base, years)
    result.pop("closed")
    result.pop("win_rate")
    result["trading_days"] = int(part.fills.gt(0).sum())
    result["fills_per_year"] = None if ytd else result["fills"] / years
    result["max_blocked_orders_in_day"] = int(part.blocked.max())
    if ytd:
        result.update(cagr=None, target=None)
    return result


def summarize():
    periods, annual = [], []
    for tag in ("early","main"):
        df = pd.read_parquet(OUT / f"{tag}_curves.parquet")
        spans = [("2014–2021","2014-01-01","2021-12-31",8)] if tag=="early" else [
            ("2022–2025","2022-01-01","2025-12-31",4),
            ("2023–2025","2023-01-01","2025-12-31",3),
            ("trailing3","2023-11-28","2026-11-27",3),
            ("2026YTD","2026-01-01","2026-11-27",1),
            ("2022–2026YTD","2022-01-01","2026-11-27", (pd.Timestamp('2026-11-27')-pd.Timestamp('2021-12-31')).days/365.2425)]
        for keys, group in df.groupby(["strategy","bps","stress"]):
            assert group.date.is_monotonic_increasing and not group.date.duplicated().any()
            meta = dict(zip(["strategy","bps","stress"],keys))
            compound = 1.
            for year in sorted(group.date.str[:4].unique()):
                row = window(group,year+"-01-01",year+"-12-31",1,year=="2026")
                annual.append({**meta,"year":year,**row})
                compound *= 1 + row["total_return"]
            np.testing.assert_allclose(compound,group.nav.iloc[-1],rtol=1e-11)
            for label,start,end,years in spans:
                periods.append({**meta,"period":label,**window(group,start,end,years,label=="2026YTD")})
    both = pd.DataFrame(periods)
    annual = pd.DataFrame(annual)
    both.to_csv(HERE/"period_results.csv",index=False,encoding="utf-8-sig")
    annual.to_csv(HERE/"annual_results.csv",index=False,encoding="utf-8-sig")
    base = both[(both.bps==10)&(~both.stress)]
    table = base[base.period=="2022–2025"].sort_values("cagr",ascending=False)
    print(table[["strategy","cagr","total_return","mdd","fills","trading_days","avg_exposure","turnover"]].round(4).to_string(index=False))
    print("Target hits",both[both.target.eq(True)][["strategy","period","bps","stress","cagr","mdd"]].to_string(index=False))
    print(base.pivot(index="strategy",columns="period",values="cagr").round(4).to_string())
    return both, annual


if __name__=="__main__":
    summarize()
