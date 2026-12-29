"""Run the preregistered stock and ETF accounts using the project's shared-cash matcher."""
from dataclasses import dataclass, field
import math

import numpy as np
import pandas as pd

from inputs import OUT, load_assets, write_json
from signals import STOCK_RULES, schedule, snapshot
from research_layer.technical_portfolio import _rebalance


@dataclass
class Account:
    rule: str
    bps: int
    stress: bool
    cash: float = 1.
    held: dict = field(default_factory=dict)
    identifiers: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=int))
    quantity: np.ndarray = field(default_factory=lambda: np.empty(0))
    error: float = 0.

    def trade(self, target, day, signal, mark, tradable, upper_lock, lower_lock, names):
        if self.rule.startswith("etf_") and bool(target) == bool(self.held):
            return 0, 0., 0
        ids = np.asarray(sorted(self.held.keys() | target.keys()), dtype=int)
        if not len(ids):
            return 0, 0., 0
        units = np.array([self.held.get(i, 0.) for i in ids])
        prices = mark[ids]
        available = tradable[ids].copy()
        rate = self.bps / 10000
        before = self.cash + units @ prices
        if self.stress:
            desired = np.array([target.get(i, 0.) for i in ids]) * before / (1 + rate)
            held_value = units * prices
            available &= ~((upper_lock[ids] & (desired > held_value)) |
                           (lower_lock[ids] & (desired < held_value)))
        weights = {names[i]: w for i, w in target.items()}
        old_cash = self.cash
        self.cash, fills, record = _rebalance(day, signal, weights, names[ids], prices, available,
                                              units, self.cash, rate, [None] * len(ids))
        # At most one rebalance per market day. Independently reconcile signed fills and fees.
        implied_cash = old_cash - math.fsum(f["delta_units"] * f["price"] + f["fee"] for f in fills)
        self.error = max(self.error, abs(implied_cash - self.cash), abs(self.cash + units @ prices + record["fees"] - before))
        assert self.error < 1e-8 and self.cash >= 0
        keep = units > 0
        self.identifiers, self.quantity = ids[keep], units[keep]
        self.held = dict(zip(self.identifiers, self.quantity))
        return len(fills), record["turnover"], len(record["blocked"])

    def value(self, mark):
        return self.quantity @ mark[self.identifiers]


def simulate(tag, start, end, assets):
    stocks, dates, panels, amounts, index, etf = assets
    names = np.append(stocks, "510300.SH")
    begin = dates.get_loc(dates[dates >= start][0])
    orders, signals = schedule(stocks, dates, panels, amounts, index, start, end)
    assert begin in orders
    write_json(OUT / f"{tag}_decisions.json", signals)
    rules = ["cash", "etf_hold", "etf_trend", "liquid_equal", *STOCK_RULES,
             *(key + "_guard" for key in STOCK_RULES)]
    accounts = [Account(rule, bps, stress) for rule in rules
                for bps, stress in [(0, False), (10, False), (20, False), (10, True)]]
    last = np.zeros(len(names))
    age = np.full(len(names), 1000)
    rows = []
    fund = {key: etf[key].to_numpy() for key in ("open", "close", "high", "low", "volume")}
    for i in range(begin-65, dates.searchsorted(end, side="right")):
        close = np.append(panels["close"][:, i], fund["close"][i])
        present = np.isfinite(close)
        age = np.where(present, 0, age + 1)
        blocked = np.r_[panels["flags"][:, i] == 2, False]
        last[blocked] = 0
        closemark = np.where(present, close, last)
        stress_close = np.where(age >= 60, 0, closemark)
        if i < begin:
            last = closemark
            continue
        day = dates[i].date().isoformat()
        today = orders.get(i, {})
        if today:
            opening = np.append(panels["open"][:, i], fund["open"][i])
            mark = np.where(present, opening, last)
            stress_open = np.where(age >= 60, 0, mark)
            high = np.append(panels["high"][:, i], fund["high"][i])
            low = np.append(panels["low"][:, i], fund["low"][i])
            volume = np.append(panels["volume"][:, i], fund["volume"][i])
            tradable = present & (volume > 0)
            flat = present & (np.abs(high - low) < 1e-9) & (last > 0)
            upper, lower = flat & (opening > 1.047 * last), flat & (opening < .953 * last)
            signal = dates[i-1].date().isoformat()
            assert signal < day and all(sum(w.values()) <= 1 + 1e-10 for w in today.values())
        for acct in accounts:
            fills, turnover, blocked_orders = 0, 0., 0
            if acct.rule in today:
                fills, turnover, blocked_orders = acct.trade(today[acct.rule], day, signal,
                    stress_open if acct.stress else mark, tradable, upper, lower, names)
            invested = acct.value(stress_close if acct.stress else closemark)
            nav = invested + acct.cash
            assert nav > 0 and 0 <= invested <= nav + 1e-10
            rows.append((day, acct.rule, acct.bps, acct.stress, nav, acct.cash, invested/nav,
                         fills, turnover, blocked_orders))
        last = closemark
    cols = ["date","strategy","bps","stress","nav","cash","exposure","fills","turnover","blocked"]
    df = pd.DataFrame(rows, columns=cols)
    df.to_parquet(OUT / f"{tag}_curves.parquet", index=False)
    cash = df[df.strategy=="cash"]
    assert (cash.nav==1.).all() and (cash.fills==0).all()
    for bps in [0, 10, 20]:
        hold = df[(df.strategy=="etf_hold") & ~df.stress & (df.bps==bps)]
        assert hold.fills.sum() == 1
        direct = etf.loc[pd.to_datetime(hold.date), "close"] / (etf.open.iloc[begin] * (1 + bps / 10000))
        np.testing.assert_allclose(hold.nav.to_numpy(), direct.to_numpy(), rtol=1e-12)
    return df, {"days": int(df.date.nunique()), "accounts":len(accounts), "max_cash_or_nav_error":max(a.error for a in accounts)}


def check_prefix(assets):
    names, dates, panel, amounts, index, _ = assets
    ends = np.flatnonzero(dates[:-1].to_period("M") != dates[1:].to_period("M"))
    used = []
    for stop in ["2016-01-01","2022-01-01","2025-12-01"]:
        sample = ends[dates[ends] < stop]
        cutoff = sample[-1] + 1
        full = snapshot(panel["close"], panel["volume"], amounts, index, sample)
        past = snapshot(panel["close"][:,:cutoff],panel["volume"][:,:cutoff],amounts[:,:cutoff],index[:cutoff],sample)
        for key in vars(full):
            np.testing.assert_equal(getattr(full,key), getattr(past,key))
        used.append(str(dates[cutoff-1].date()))
    return used


def main():
    assets = load_assets()
    checks = {"signal_prefixes": check_prefix(assets)}
    for tag, start, end in [("early","2014-01-01","2021-12-31"),("main","2022-01-01","2026-11-27")]:
        _, checks[tag] = simulate(tag,pd.Timestamp(start),pd.Timestamp(end),assets)
        print(tag,checks[tag],flush=True)
    write_json(OUT/"checks.json",checks)


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from app_layer.research_storage import study_command

    with study_command(OUT):
        main()
