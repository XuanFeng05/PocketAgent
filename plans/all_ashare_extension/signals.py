"""Month-end signals. Indices in each order refer to the immutable local universe."""
from dataclasses import dataclass

import numpy as np

STOCK_RULES = ("low_beta", "momentum_top", "momentum_decile", "reversal", "channel")


@dataclass
class Snapshot:
    pool: np.ndarray
    beta: np.ndarray
    momentum: np.ndarray
    recent: np.ndarray
    breakout: np.ndarray
    exit_channel: np.ndarray
    daily: np.ndarray
    market_on: bool


def snapshot(prices, volume, amounts, index, month_ends):
    t = month_ends[-1]
    monthly = prices[:, month_ends[-13:]]
    daily = prices[:, t - 126:t + 1]
    value = amounts[:, t - 62:t + 1]
    valid = (np.isfinite(monthly).all(axis=1) & np.isfinite(daily).all(axis=1)
             & (volume[:, t] > 0) & ((value > 0).sum(axis=1) >= 60))
    eligible = np.flatnonzero(valid)
    liquid = np.nanmedian(np.where(value[eligible] > 0, value[eligible], np.nan), axis=1)
    # Matrix row ids follow sorted stock code and settle equal-score ties.
    liquid_order = eligible[np.lexsort((eligible, -liquid))]
    pool = liquid_order[:(len(eligible) + 1) // 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        returns = daily[:, 1:] / daily[:, :-1] - 1
        momentum = monthly[:, -2] / monthly[:, 0] - 1
        recent = monthly[:, -1] / monthly[:, -2] - 1
        breakout = monthly[:, -1] / monthly[:, -11:-1].max(axis=1) - 1
    index_daily = index[t - 126:t + 1]
    market = index_daily[1:] / index_daily[:-1] - 1
    deviations = market - market.mean()
    beta = (returns * deviations).sum(axis=1) / np.dot(deviations, deviations)
    exit_channel = (~np.isfinite(monthly[:, -4:]).all(axis=1) |
                    (monthly[:, -1] < monthly[:, -4:-1].min(axis=1)))
    market_on = bool(index[t] > index[month_ends[-10:]].mean())
    return Snapshot(pool, beta, momentum, recent, breakout, exit_channel, returns[:, -63:], market_on)


def rank(candidates, metric):
    return candidates[np.lexsort((candidates, -metric[candidates]))]


def decile_sample(ranked):
    size = max(1, int(np.ceil(len(ranked) * .1)))
    group = ranked[:size]
    if len(group) <= 20:
        return group
    midpoints = ((np.arange(20) + .5) * len(group) / 20).astype(int)
    return group[midpoints]


def lists_at_close(snap, previous, quarter):
    beta = rank(snap.pool, -snap.beta)[:20] if quarter else previous["low_beta"]
    momentum = rank(snap.pool, snap.momentum)
    recent_losers = rank(snap.pool, -snap.recent)
    survivors = [int(j) for j in previous.get("channel", []) if not snap.exit_channel[j]]
    candidates = snap.pool[snap.breakout[snap.pool] > 0]
    entrants = [int(j) for j in rank(candidates, snap.breakout) if j not in survivors]
    return {"low_beta": beta, "momentum_top": momentum[:20],
            "momentum_decile": decile_sample(momentum), "reversal": decile_sample(recent_losers),
            "channel": np.array((survivors + entrants)[:20], dtype=int)}


def schedule(names, dates, panels, amounts, index, start, end):
    result = {}
    audit = []
    ends = []
    past = {}
    etf = len(names)
    for i in range(1, len(dates)):
        if dates[i].to_period("M") == dates[i-1].to_period("M"):
            continue
        ends.append(i - 1)
        if not start <= dates[i] <= end:
            continue
        snap = snapshot(panels["close"], panels["volume"], amounts, index, ends)
        quarter = not past or dates[i].month in (1, 4, 7, 10)
        picks = lists_at_close(snap, past, quarter)
        orders = {"liquid_equal": {int(j): 1 / len(snap.pool) for j in snap.pool},
                  "cash": {}, "etf_trend": {etf: 1.} if snap.market_on else {},
                  "etf_hold": {etf: 1.}}
        for key, selected in picks.items():
            if key != "low_beta" or quarter:
                orders[key] = {int(j): .05 for j in selected}
            scale = 0.
            if len(selected) and snap.market_on:
                basket = snap.daily[selected].sum(axis=0) / 20
                if np.isfinite(basket).all():
                    sigma = basket.std(ddof=1) * np.sqrt(252)
                    scale = min(1., .12 / sigma) if sigma > 0 else 1.
            orders[key + "_guard"] = {int(j): scale / 20 for j in selected} if scale else {}
            audit.append(dict(signal=str(dates[i-1].date()), execution=str(dates[i].date()),
                              rule=key, pool=len(snap.pool), market_on=snap.market_on,
                              selected=[str(names[j]) for j in selected], defensive_scale=scale))
        result[i] = orders
        past = picks
    return result, audit
