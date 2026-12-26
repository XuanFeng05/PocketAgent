"""End-of-day long/cash signals and descriptive, matured historical frequencies."""
from __future__ import annotations

import math
import numpy as np
import pandas as pd

from feature_layer.technical_snapshot import rounded
from feature_layer.user_trend import _wilder_average

MIN_CASES = 20
WINDOWS = (5, 10, 20)
FEE = .001
NAMES = {"buy": "买入", "hold": "持有", "trim": "减仓", "exit": "卖出", "none": "资料不足"}


def daily_signals(daily: pd.DataFrame, weekly: pd.DataFrame) -> pd.DataFrame:
    """Use a weekly slope only at the close of a completed week."""
    close = daily.close
    s = pd.DataFrame(index=daily.index)
    for n in (13, 26):
        s[f"ema{n}"] = close.ewm(span=n, adjust=False).mean()
        week = weekly.close.ewm(span=n, adjust=False, min_periods=26).mean()
        s[f"week{n}"] = (100 * week.pct_change(fill_method=None)).reindex(s.index, method="ffill")
    s["week_end"] = weekly.index.to_series().reindex(s.index, method="ffill")
    s["week_up"] = (s.week13 > 0) & (s.week26 > 0)
    s["week_down"] = (s.week13 < 0) & (s.week26 < 0)
    prev = close.shift()
    tr = pd.concat([daily.high-daily.low, (daily.high-prev).abs(), (daily.low-prev).abs()], axis=1).max(axis=1)
    s["atr"] = _wilder_average(tr, 14)
    force = close.diff().fillna(0) * daily.volume
    for n in (2, 13):
        s[f"efi{n}"] = force.ewm(span=n, adjust=False).mean()
    s["efi_rising"] = s.efi2.diff() > 0
    s["high_ref"] = daily.high.shift()
    s["below"] = (close < s.ema26).rolling(3, min_periods=3).sum()
    s["pullback"] = (daily.low.between(s.ema26, s.ema13) & (close >= s.ema13) & s.efi_rising)
    s["breakout"] = (close > s.high_ref) & (s.efi2 > 0) & (close >= s.ema13)
    s["extended"] = close > s.ema13 + s.atr
    s["eligible"] = (s.week13.notna() & s.week26.notna() & s.atr.gt(0)
                     & (daily.volume > 0) & (daily.high > daily.low))
    buy = s.week_up & (s.ema13 > s.ema26) & ~s.extended & (s.pullback | s.breakout)
    s["signal"] = np.select(
        [~s.eligible, s.below.eq(3), s.week_down | (close < s.ema26), buy],
        ["none", "exit", "trim", "buy"], default="hold")
    s["state_change"] = s.signal.ne(s.signal.shift())
    return s


def describe(daily: pd.DataFrame, s: pd.DataFrame) -> dict:
    r=s.iloc[-1]
    label=r.signal
    close=daily.close.iloc[-1]
    if label=="none":
        why="需要 27 根完整周线、有效日线波动及可用成交区间。"
    elif label=="exit":
        why="连续三个日收盘低于 EMA26，触发趋势退出。"
    elif label=="trim":
        why="周 EMA13 和 EMA26 同时下降。" if r.week_down else "收盘跌到日 EMA26 下方，趋势走弱。"
    elif label=="buy":
        why="周双均线上行，日线回踩均线带后收复 EMA13，EFI2 回升。" if r.pullback else "周双均线上行，日收盘突破前一日高点，EFI2 为正。"
    elif not r.week_up:
        why="周 EMA13、EMA26 还没有同时上行。"
    elif r.ema13<=r.ema26:
        why="日 EMA13 尚未高于 EMA26。"
    elif r.extended:
        why="收盘高于日 EMA13 加 1 ATR，等待回落。"
    else:
        why="尚未出现符合规则的回踩确认或前高突破。"
    level = s.loc[s.state_change].index[-1]
    return dict(signal=label, label=NAMES[label],why=why,since=level.date().isoformat(),
                asof=s.index[-1].date().isoformat(),price=rounded(close),
                e13=rounded(r.ema13),e26=rounded(r.ema26),atr=rounded(r.atr),
                w13=rounded(r.week13),w26=rounded(r.week26),
                week_end=None if pd.isna(r.week_end) else r.week_end.date().isoformat(),
                efi2=rounded(r.efi2),efi13=rounded(r.efi13),efi_rising=bool(r.efi_rising),
                below=int(r.below) if pd.notna(r.below) else 0,
                prior_high=rounded(r.high_ref),cap_price=rounded(r.ema13+r.atr),
                volume_ratio=rounded(daily.volume.iloc[-1]/daily.volume.iloc[-21:-1].mean()) if len(s)>=21 else None,
                changes=[dict(date=t.date().isoformat(),code=x.signal,price=rounded(daily.loc[t,"close"]))
                         for t,x in s[s.state_change & s.eligible].tail(8).iloc[::-1].iterrows()])


def _sample(daily, eligible, horizon, start):
    """Forward labels start next open. Reuse a signal day at most at the prior window's close."""
    keep=[]
    earliest=start
    for i in np.flatnonzero(eligible):
        if i>=earliest:
            keep.append(i)
            earliest=i+horizon
    starts=np.asarray(keep,dtype=int)
    n=len(starts)
    data=dict(n=n, first=None, last=None, wins=0,losses=0,rate=None,mean=None,median=None,ci=None,downside=None)
    if not n:return data
    fee=FEE
    returns=daily.close.to_numpy()[starts+horizon]*(1-fee)/(daily.open.to_numpy()[starts+1]*(1+fee))-1
    wins=int((returns>0).sum())
    data.update(first=daily.index[starts[0]].date().isoformat(),last=daily.index[starts[-1]+horizon].date().isoformat(),
                wins=wins,losses=int((returns<0).sum()))
    if n<MIN_CASES:return data
    p=wins/n
    z=1.95996398454
    den=1+z*z/n
    center=(p+z*z/(2*n))/den
    half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    data.update(rate=rounded(p),mean=rounded(np.mean(returns)),median=rounded(np.median(returns)),
                downside=rounded(np.quantile(returns,.1)),ci=[rounded(max(0,center-half)),rounded(min(1,center+half))])
    return data


def outcomes(daily:pd.DataFrame,signals:pd.DataFrame,calendar:pd.DatetimeIndex) -> list[dict]:
    """Same daily state, trailing ten years. Only windows with known stated entry and exit."""
    state=signals.signal.iloc[-1]
    ids=calendar.get_indexer(daily.index.normalize())
    if (ids<0).any():raise ValueError("交易日历与日线未对齐。")
    first=daily.index.searchsorted(daily.index[-1]-pd.DateOffset(years=10))
    i=np.arange(len(daily))
    usable=(daily.high.to_numpy()>daily.low.to_numpy()) & (daily.volume.to_numpy()>0)
    out=[]
    for horizon in WINDOWS:
        start=np.minimum(i+1,len(ids)-1)
        end=np.minimum(i+horizon,len(ids)-1)
        valid=(i+horizon<len(ids)) & (ids[end]-ids==horizon) & usable[start] & usable[end]
        valid &= signals.eligible.to_numpy() & (i>=first)
        same=valid & (signals.signal.to_numpy()==state) & (state!="none")
        out.append(dict(horizon=horizon,same=_sample(daily,same,horizon,first),
                        market=_sample(daily,valid,horizon,first)))
    return out
