"""Price-only tests of cancelling a risk sale at the signal close.

Run --stage develop first. Lock the preferred definition, then use --stage check.
Do not use this event study to approximate a continuous portfolio.
"""
import os
import sys
import argparse
from pathlib import Path

for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE.parent / "stock_skill")]
from app_layer.research_storage import study_command
from skills_data import (np, pd, Study, TURNS, OUT as SOURCE, VALID, BUY, SELL,
                         BLOCK, BUY_C, load, profit, hac)

OUT = SOURCE.parent / "breakout_guard_20261127" / "structure"
BOOK = SOURCE / "recovery_intervals.parquet"
HORIZONS = (20, 60)
FEE = .001
EPS = 1.e-6  # high and low are float32, while the close is float64
RETURN_EPS = 1.e-10  # exclude mathematical ties such as 11 / 10 - 1 > .10 in float64
STEP = 768


def structure(bars, ranges, stocks, times):
    """One small batch of unordered (stock, calendar date) positions, t included.

    Returns masks from observed prices only. Missing quotes anywhere in the
    65-day block or an adjustment quarantine invalidate all price exceptions.
    """
    s = np.asarray(stocks)[:, None]
    t = np.broadcast_to(times, (len(s),))[:, None] - np.arange(64, -1, -1)
    if t.size and t.min() < 0:
        raise ValueError("65 market days required")
    flag, c = bars["flag"][s, t], bars["cl"][s, t]
    hl = ranges[s, t]
    low, high = hl[:, :, 0].astype(float), hl[:, :, 1].astype(float)
    ok = (((flag & (VALID | BLOCK)) == VALID) & (low > 0.) &
          (low <= c * (1 + EPS)) & (high >= c * (1 - EPS))).all(axis=1)
    # Freeze the reference at t-5 to avoid moving the target during the breakout.
    top, bottom = high[:, :60].max(1), low[:, :60].min(1)
    compression = (high[:, 40:60].max(1) - low[:, 40:60].min(1)) <= .5 * (top - bottom)
    above = c[:, -5:] > top[:, None] * (1 + EPS)
    accepted = ok & above[:, -1] & (above.sum(axis=1) >= 2)
    # A fresh high compares only to t-60 ... t-1, not to today's high.
    prior = high[:, 4:-1].max(1) * (1 + EPS)
    fresh = ok & (c[:, -1] > prior)
    upper = (high[:, -1] - c[:, -1]) <= (.25 * (high[:, -1] - low[:, -1]) + EPS * c[:, -1])
    at_high = high[:, -2:] <= c[:, -2:] * (1 + EPS)
    r5 = np.divide(c[:, -1], c[:, -6], out=np.ones(len(s)), where=ok) - 1.
    return {
        "complete": ok,
        "rejected": ok & (high[:, -1] > prior) & ~fresh,
        "fresh": fresh,
        "fresh_upper": fresh & upper,
        "fresh_high": fresh & at_high[:, -1],
        "fresh_two_highs": fresh & at_high.all(axis=1) & (c[:, -2] > c[:, -3]),
        "accepted": accepted,
        "accepted_upper": accepted & upper,
        "tight_accepted": accepted & compression,
        "tight_fresh": ok & compression & (c[:, -1] > top * (1 + EPS)) & fresh,
        # Added in development after inspecting signal-day momentum and price shape.
        "fresh_wick": fresh & ~at_high[:, -1],
        "sprint_high": ok & (r5 > .10 + RETURN_EPS) & at_high[:, -1],
        "pullback": ok & (r5 < -.05 - RETURN_EPS) & (c[:, -1] < c[:, -21]*(1.-RETURN_EPS)),
    }


def actual_sales(q, start_year, end_year, stop):
    """At stop, ignore later sales and do not even request their repurchase labels."""
    common = [("label_year", ">=", start_year), ("label_year", "<=", end_year),
              ("initial", "=", False), ("sold", "<", stop)]
    a = pd.read_parquet(BOOK, filters=common, columns=[
        "s", "signal", "sold", "exit_price", "delayed", "label_year", "sell_rank"])
    b = pd.read_parquet(BOOK, filters=common + [("back", "<", stop), ("closed", "=", True)],
                        columns=["s", "signal", "back", "in_price", "buy_rank", "gain", "share_ratio"])
    a = a.merge(b, on=["s", "signal"], how="left", validate="1:1", sort=False)
    a = a.sort_values(["s", "signal"]).reset_index(drop=True)
    s, t, sold = (a[k].to_numpy() for k in ("s", "signal", "sold"))
    lo = q.span("test")[0]
    assert np.all((t >= lo) & (sold > t) & (sold < t + 20) & (sold < stop))
    assert np.array_equal(a.label_year, q.years[t]) and np.array_equal(a.delayed, sold-t-1)
    assert np.all(q.bars["flag"][s, sold] & SELL)
    assert np.all(a.sell_rank <= np.float32(.1))
    h = load("history")
    np.testing.assert_array_equal(h[t-lo, s, 2], a.sell_rank)
    np.testing.assert_allclose(q.bars["op"][s, sold], a.exit_price, rtol=1.e-12)
    for lag in range(1, int(a.delayed.max())+1):
        i = a.delayed.to_numpy() >= lag
        assert not np.any(q.bars["flag"][s[i], t[i]+lag] & SELL)
    i = a.back.notna().to_numpy()
    back = a.back.to_numpy()[i].astype(int)
    assert np.all((back > sold[i]) & (back < stop))
    assert np.all(q.bars["flag"][s[i], back] & BUY)
    np.testing.assert_allclose(q.bars["op"][s[i], back], a.in_price[i], rtol=1.e-12)
    np.testing.assert_array_equal(h[back-1-lo, s[i], 2], a.buy_rank[i])
    assert np.all(a.buy_rank[i] > .50)
    # Check for an earlier fill, even when the position is still open at stop.
    for k, out, until in zip(s, sold, a.back.fillna(stop).to_numpy(int)):
        offer = (q.bars["flag"][k, out+1:until] & BUY) != 0
        assert not np.any(offer & (h[out-lo:until-lo-1, k, 2] > .50))
    ratio = a.in_price[i] / a.exit_price[i]
    np.testing.assert_allclose(profit(-1, ratio, FEE), a.gain[i], atol=1.e-12)
    np.testing.assert_allclose((1.-FEE)/(1.+FEE)/ratio, a.share_ratio[i], atol=1.e-12)
    return a


def prepare(q, a, stop):
    s, t, sold = (a[k].to_numpy() for k in ("s", "signal", "sold"))
    ranges = np.load(TURNS / "ranges.npy", mmap_mode="r")
    for j in range(0, len(s), STEP):
        sl = slice(j, j + STEP)
        flags = structure(q.bars, ranges, s[sl], t[sl])
        if j == 0:
            masks = {k: np.zeros(len(s), bool) for k in flags}
        for k, f in flags.items():
            masks[k][sl] = f
    a["signal_to_sale"] = a.exit_price / q.bars["cl"][s,t] - 1
    a["symbol"] = q.stocks.symbol.to_numpy()[s]
    a["signal_date"] = q.days[t]
    a["sold_date"] = q.days[sold]
    mature = a.back.notna()
    a.loc[mature, "back_date"] = q.days[a.back[mature].to_numpy(int)]
    for n in HORIZONS:
        # Mark at the close of actual sale day + n-1. Carry stale quotes for
        # valuation only, never manufacture a fill on a suspension or upper lock.
        end = sold + n - 1
        i = end < stop
        u, v = s[i], end[i]
        flags = q.bars["flag"][u, v]
        assert not any(np.any(q.bars["flag"][u, v-k] & BLOCK) for k in range(n))
        a.loc[i, f"free{n}"] = (flags & BUY_C) != 0
        a.loc[i, f"live{n}"] = (flags & VALID) != 0
        while True:
            missing = (q.bars["flag"][u, v] & VALID) == 0
            if not missing.any():
                break
            v[missing] -= 1
            assert (v >= sold[i]).all()
        a.loc[i, f"price{n}"] = q.bars["cl"][u, v]
        a.loc[i, f"end{n}"] = end[i]
    return a.join(pd.DataFrame(masks))


def summary(a, label, stop, keys):
    out = []
    choices = {"all": np.ones(len(a), bool), **{k: a[k].to_numpy() for k in keys}}
    s, t, sold = (a[k].to_numpy() for k in ("s", "signal", "sold"))
    for h, amount, final in [("back", "in_price", "back"),
                             *((str(n), f"price{n}", f"end{n}") for n in HORIZONS)]:
        valid = a[final].to_numpy() < stop
        ratio = (a[amount] / a.exit_price).to_numpy()
        change = ratio - 1
        edge = -profit(-1, ratio, FEE)
        # One unit of capital at each prior sale. No date/stock independence assumed.
        ups = np.maximum(edge, 0.)
        downs = np.maximum(-edge, 0.)
        calendar = np.arange(t.min(), t.max()+1)
        lag = 120 if h == "back" else 2*int(h)
        for k, keep in choices.items():
            i = valid & keep
            stats = dict(period=label, horizon=h, rule=k, sales=int(keep.sum()), n=int(i.sum()),
                         pending=int((keep & ~valid).sum()), delayed=int((keep & (sold > t+1)).sum()))
            if not i.any():
                out.append(stats)
                continue
            z, x = edge[i], change[i]
            day = pd.Series(z).groupby(t[i]).mean()
            ci = hac(day.reindex(calendar).to_numpy(), lag)
            peers = valid & ~keep & choices["complete"]
            other = pd.Series(edge[peers]).groupby(t[peers]).mean()
            paired = hac((day - other).reindex(calendar).to_numpy(), lag)
            big_up = (x >= .10-RETURN_EPS)
            big_down = (x <= -.10+RETURN_EPS)
            stats.update(stocks=len(np.unique(s[i])), days=len(day), price=x.mean(),
                         gap=a.signal_to_sale.to_numpy()[i].mean(), saved_n=int((z > 0.).sum()),
                         lost_n=int((z < 0.).sum()), edge=z.mean(), median=np.median(z),
                         geo=np.expm1(np.log(ratio[i]*(1.+FEE)/(1.-FEE)).mean()),
                         daily=day.mean(), positive=(z > 0.).mean(),
                         daily_lo=ci["lo"], daily_hi=ci["hi"],
                         paired_days=paired["days"], paired=paired["diff"],
                         paired_lo=paired["lo"], paired_hi=paired["hi"],
                         avoided=ups[i].sum(), forfeited=downs[i].sum(),
                         capture=ups[i].sum()/ups[valid].sum(), sacrifice=downs[i].sum()/downs[valid].sum(),
                         up10=int(big_up.sum()), down10=int(big_down.sum()), up10_rate=big_up.mean(),
                         down10_rate=big_down.mean(), clipped=np.clip(z, -.20, .20).mean(),
                         span=(a[final].to_numpy()[i]-sold[i]+int(h != "back")).mean())
            if h != "back":
                stats["stale"] = int((~a[f"live{h}"].to_numpy()[i].astype(bool)).sum())
                stats["locked_or_stale"] = int((~a[f"free{h}"].to_numpy()[i].astype(bool)).sum())
            out.append(stats)
    return out


def cross_cut(q, stop):
    """Reconcile 2019-2023 signal dates with sales or recoveries across the cut."""
    cut = int(q.years.searchsorted(2024))
    cols = ["label_year", "initial", "sold", "back", "closed"]
    d = pd.read_parquet(BOOK, columns=cols)
    d["sample"] = np.select(
        [d.initial, d.label_year >= 2024, d.sold >= cut, d.back >= cut],
        ["initial", "check", "sale_after_cut", "not_recovered_at_cut"],
        default="develop_closed")
    assert np.all((d.back < stop) == d.closed)
    return d.groupby(["sample", "label_year", "closed"], as_index=False).size()


def digest(table, stage):
    keep = ["all", "fresh", "accepted", "tight_accepted", "fresh_high", "fresh_two_highs",
            "fresh_wick", "sprint_high", "pullback"]
    text = ["# 仅看信号日价格结构", "",
            "所有百分数均以继续持有相对原卖出为正。豁免免去的卖飞金额与损失的下跌保护分别除以同期全组对应总金额。"
            "每笔使用相同卖出本金，不能当作账户收益。详细口径见 structure_design.md。", "",
            "原买回按真实模拟成交计价。20 日及 60 日从实际卖出开盘至第 N 日收盘，停牌用最后报价，"
            "固定终点不保证可买。每年按信号日分组，允许到本阶段末结算。另见 CSV 内各年截至当年末的 asof 口径。"]
    for h, title in [("back", "原恢复买回"), ("20", "固定 20 日"), ("60", "固定 60 日")]:
        text += ["", f"## {title}", "",
                 "|信号年|价格条件|已完|未完|扣费净差|股数几何差|日期等权|少卖飞金额占比|漏避损金额占比|涨≥10%|跌≥10%|",
                 "|--|--|--:|--:|--:|--:|--:|--:|--:|--:|--:|"]
        for x in table[(table.horizon == h) & table.rule.isin(keep)].itertuples():
            if x.period.endswith("_asof"):
                continue
            text.append(f"|{x.period}|{x.rule}|{x.n}|{x.pending}|{x.edge:.2%}|{x.geo:.2%}|"
                        f"{x.daily:.2%}|{x.capture:.2%}|{x.sacrifice:.2%}|{x.up10}|{x.down10}|")
    (OUT / f"{stage}.md").write_text("\n".join(text)+"\n", encoding="utf-8")


def run(stage):
    q = Study()
    assert q.days[-1] == "2026-11-27"
    y0, y1 = (2019, 2023) if stage == "develop" else (2024, 2026)
    stop = int(q.years.searchsorted(y1+1))
    a = actual_sales(q, y0, y1, stop)
    a = prepare(q, a, stop)
    keys = a.columns[a.columns.get_loc("complete"):].tolist()
    rows = summary(a, stage, stop, keys)
    for year, u in a.groupby("label_year"):
        rows.extend(summary(u, str(year), stop, keys))
        own = int(q.years.searchsorted(year+1))
        v = u[u.sold < own]
        rows.extend(summary(v, f"{year}_asof", own, keys))
    table = pd.DataFrame(rows)
    assert np.array_equal(a.fresh, a.fresh_high | a.fresh_wick)
    assert not (a.fresh_high & a.fresh_wick).any()
    assert (table.n + table.pending == table.sales).all()
    np.testing.assert_allclose(table.edge * table.n, table.avoided - table.forfeited, atol=1.e-10)
    OUT.mkdir(exist_ok=True, parents=True)
    table.to_csv(OUT / f"{stage}.csv", encoding="utf-8-sig", index=False)
    a.to_parquet(OUT / f"{stage}_sales.parquet", index=False)
    digest(table, stage)
    if stage == "check":
        ledger = cross_cut(q, stop)
        assert len(a) == ledger.loc[ledger["sample"] == "check", "size"].sum()
        ledger.to_csv(OUT / "cut_audit.csv", encoding="utf-8-sig", index=False)
        print("Validation saved to", OUT / "check.md")
        return
    cols = "horizon rule sales n pending edge geo median daily clipped positive capture sacrifice up10_rate down10_rate".split()
    print(table.loc[table.period == stage, cols].round(4).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("develop", "check"), required=True)
    args = parser.parse_args()
    with study_command(OUT):
        run(args.stage)
