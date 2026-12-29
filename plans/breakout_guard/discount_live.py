"""Daily execution of a conditional limit buy after selling a breakout.

Only the market history, study bounds and each account's inception are inputs.
The original cash intervals and candidate event tables are never consulted.
"""
from guard_data import (
    BUY, SELL, STRICT_BUY, STRICT_SELL, FEE, FLOOR, RESET, Book, Market, np, pd,
)


def _breakout(m, signal, symbols):
    """Check the warning close against all 60 preceding intraday highs."""
    result = np.zeros(len(symbols), bool)
    ready = signal >= 60
    if ready.any():
        u, s = signal[ready], symbols[ready]
        dates = u[:, None] - np.arange(1, 61)
        valid = m.valid(dates, s[:, None]).all(axis=1)
        highest = m.high(dates, s[:, None]).max(axis=1)
        result[ready] = valid & (m.c[u, s] > highest * 1.000001)
    return result


def _limits(m, u, symbols, sold_price):
    """Build one opening order per qualifying close, before observing the open."""
    caps = np.zeros(len(symbols))
    if u < 4 or not len(symbols):
        return caps
    dates = u - np.arange(5)
    prices = m.c[dates[:, None], symbols]
    close = prices[0]
    ok = m.valid(dates[:, None], symbols).all(axis=0)
    ok &= (close > prices[1] * 1.000001) & (close > prices.mean(axis=0) * 1.000001)
    ok &= close / sold_price <= .90 + 1.e-10
    caps[ok] = np.minimum(.90 * sold_price[ok], 1.01 * close[ok])
    return caps


def run_live(m: Market, b: Book, mode: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Replay base, shadow, or active accounts, with no precomputed trade dates.

    All actions use the decision close before the execution open, shifted by
    b.delay in a latency stress run. A missed limit order must qualify again.
    """
    if mode not in ("base", "shadow", "active"):
        raise ValueError(f"Unknown discount mode {mode!r}")
    s, first = b.s, b.first
    n = len(s)
    buy_flag, sell_flag = (STRICT_BUY, STRICT_SELL) if b.strict else (BUY, SELL)
    cash = np.ones(n)
    units = np.zeros(n)
    value, peak, draw = cash.copy(), cash.copy(), units.copy()
    inside, sells, early = (np.zeros(n, int) for _ in range(3))
    next_alarm = np.zeros(n, int)
    expires, source, sold = (np.full(n, -1, int) for _ in range(3))
    sale_price = np.zeros(n)
    eligible = np.zeros(n, bool)
    # Only shadow mode can be invested while the original rule is still out.
    waiting = np.zeros(n, bool)
    records = []

    for t in range(b.lo + 1 + b.delay, b.hi):
        u = t - 1 - b.delay
        rank = m.rank(u, s)
        held = units > 0
        alarm = (t >= first) & (t >= next_alarm) & (rank <= FLOOR)
        next_alarm[alarm] = t + 20  # Cash and shadow-only warnings consume the clock too.
        submit = alarm & held & ~waiting
        expires[submit] = t + 18
        source[submit] = u

        flat = ~held & (t > first)
        if mode != "base":
            candidates = np.flatnonzero(flat & eligible & (sold <= u) &
                                        (rank > FLOOR) & (rank <= RESET))
            caps = _limits(m, u, s[candidates], sale_price[candidates])

        flags, price = m.flag[t, s], m.o[t, s]
        buyable = (flags & buy_flag) != 0
        exit_now = held & (t <= expires) & ((flags & sell_flag) != 0)
        restore = (rank > RESET) & buyable
        waiting[restore] = False
        buy = ((t == first) & ~alarm & buyable) | (flat & restore)
        if mode != "base" and len(candidates):
            hit = buyable[candidates] & (price[candidates] < caps * (1. - 1.e-6))
            idx = candidates[hit]
            if len(idx):
                records.extend((s[i], sold[i], t, source[i]) for i in idx)
                early[idx] += 1
                buy[idx] = True
                if mode == "shadow":
                    waiting[idx] = True

        if exit_now.any():
            cash[exit_now] = units[exit_now] * price[exit_now] * (1. - FEE)
            units[exit_now] = 0.
            expires[exit_now] = -1
            sells[exit_now] += 1
            if mode != "base":
                sold[exit_now] = t
                sale_price[exit_now] = price[exit_now]
                eligible[exit_now] = _breakout(m, source[exit_now], s[exit_now])
        units[buy] = cash[buy] / (price[buy] * (1. + FEE))
        cash[buy] = 0.
        eligible[buy] = False

        inside += units > 0
        value = np.where(units > 0, units * m.c[t, s] * (1. - FEE), cash)
        peak = np.maximum(peak, value)
        draw = np.minimum(draw, value / peak - 1.)

    days = np.datetime64(m.days[b.hi - 1]) - np.asarray(m.days[first], dtype="datetime64[D]")
    years = days.astype(float) / 365.2425
    annual = np.where(years >= 1., np.expm1(np.log(value) / np.maximum(years, 1.)), np.nan)
    paths = pd.DataFrame(dict(s=s, years=years, first=first, annual=annual, ret=value-1.,
                              dd=draw, invest=inside/(b.hi-first), early=early, sells=sells,
                              cohort=b.cohort))
    events = pd.DataFrame(records, columns=["s", "sold", "fill", "signal"], dtype=int)
    return paths, events
