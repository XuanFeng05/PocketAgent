"""Frozen sale windows, next-open purchases. Run --stage early before --stage review."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
pa.set_cpu_count(1)
pa.set_io_thread_count(1)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from app_layer.research_storage import study_command
REPORTS = ROOT / "runtime_layer/reports"
OLD = REPORTS / "stock_skill_20261127"
PANEL = REPORTS / "market_attribution_20261127/calendar_panel.npy"
OUT = REPORTS / "breakout_guard_20261127/reentry"
BUY, SELL, VALID = 1, 2, 16  # plans/signal_pairs/pair_data.py
RULES = ("atr1", "stand", "retest", "thaw", "cool")
FIELDS = "s symbol signal sold back initial closed exit_price in_price exit_date".split()
FEE_FACTOR = .999 / 1.001


def confirmations(c, ok, rank, age, sale, atr, level, market5, inc, panic5):
    """Six closes and valid flags, oldest first, ending today. age=0 on actual sale day.

    Returns extra close signals only. Combine with rank > .50 for an open cash
    account. Do not use before an actual sale, including the first skipped buy.
    """
    today, prev, prior = c[-1], c[-2], c[-3]
    risk_ok = ok[-1] & (rank > np.float32(.1))
    strong = risk_ok & ok[0] & (today > c[0] * (1 + market5))
    return {
        "atr1": ok[-1] & (today > sale + atr),
        "stand": strong & (age >= 1) & ok[-2] & (prev > level) & (today > level),
        "retest": strong & (age >= 2) & ok[-3] & ok[-2] & (prior > level)
                  & (prev < prior) & (np.abs(prev - level) <= .5 * atr)
                  & (today > np.maximum(prev, level)),
        "thaw": strong & ok[-2] & (today > prev) & panic5 & (inc >= .8),
        "cool": strong & (age >= 5) & ok.all(axis=0) & (rank > np.float32(.3))
                & (today > c[:-1].max(axis=0)) & (today <= sale + atr) & (inc >= .5),
    }


def tape(end):
    cal = pd.read_csv(REPORTS / "factor_increment_20261127/calendar.csv",
                      usecols=["date", "inc", "below"], float_precision="round_trip")
    days = cal.date.to_numpy()
    lo, cut, hi = days.searchsorted(["2019-01-01", "2024-01-01", "2026-11-28"])
    assert days[lo] == "2019-01-02" and days[hi - 1] == "2026-11-27" and hi == len(days)
    stop = cut if end == "early" else hi
    index = np.load(OLD / "index.npy", mmap_mode="r")
    off = hi - len(index)
    assert off == days.searchsorted("2011-01-01") - 160
    broad = np.zeros(stop)
    broad[off:] = index[:stop - off, 0]
    five = pd.Series(1 + broad).rolling(5).apply(np.prod, raw=True).to_numpy() - 1
    panic = cal.below.iloc[:stop].shift().rolling(5).max().to_numpy() >= .8
    rows = []
    for batch in pq.ParquetFile(OLD / "recovery_intervals.parquet").iter_batches(
            batch_size=2048, columns=FIELDS, use_threads=False):
        b = batch.to_pandas(use_threads=False)
        rows.append(b[b.sold < stop])
    d = pd.concat(rows, ignore_index=True).sort_values("sold").reset_index(drop=True)
    assert np.all(d.exit_date == days[d.sold])
    assert np.array_equal(d.closed, d.back < hi)
    if end == "early":
        d.loc[d.back >= stop, "in_price"] = np.nan
        d["back"] = np.minimum(d.back, stop)
        d["closed"] = d.back < stop
    d["year"] = days[d.signal].astype("datetime64[Y]").astype(int) + 1970
    d["period"] = np.where(d.signal >= cut, "review", np.where(d.back < cut, "early", "boundary"))
    return days[:stop], lo, cut, d, five, cal.inc.to_numpy()[:stop], panic


def simulate(days, lo, d, five, inc, panic):
    """Stream the original exits only. Never inspect the baseline back date when deciding."""
    n, k, stop = len(d), len(RULES), len(days)
    sold, signal, stock = (d[x].to_numpy() for x in ("sold", "signal", "s"))
    init = d.initial.to_numpy()
    price = d.exit_price.to_numpy()
    atr, level = np.zeros(n), np.zeros(n)
    baseline = np.full(n, stop, dtype=int)
    base_price = np.full(n, np.nan)
    first = np.full((k, n), -1, dtype="i4")
    fill = np.full_like(first, -1)
    blocked = np.zeros_like(first)
    paid = np.full((k, n), np.nan)
    bottom = np.full((k, n), np.inf)
    request = np.zeros((k, n), bool)
    base_request = np.zeros(n, bool)
    active = np.array([], int)
    lookback = 40
    assert (sold - signal).max() <= lookback - 19
    for begin in range(lo + 1, stop, 40):
        end = min(begin + 40, stop)
        start = begin - lookback
        # Reopen mmap by date slab to bound resident pages on memory-constrained hosts.
        p = np.load(PANEL, mmap_mode="r")[start:end]
        hist = np.load(OLD / "history.npy", mmap_mode="r")[begin-lo:end-lo, :, 2]
        for t in range(begin, end):
            j = t - start
            ids = stock[active]
            buyable = (p["flag"][j, ids] & BUY) != 0
            restore = buyable & base_request[active]
            done = active[restore]
            baseline[done] = t
            base_price[done] = p["open"][j, stock[done]]
            triggers = request[:, active]
            blocked[:, active] += triggers & ~buyable
            row, pos = np.nonzero(triggers & buyable & ~restore)
            early = active[pos]
            fill[row, early] = t
            paid[row, early] = p["open"][j, stock[early]]
            assert not np.any(init[early])
            left, right = sold.searchsorted([t, t + 1])
            new = np.arange(left, right)
            if len(new):
                s, u = stock[new], signal[new] - start
                np.testing.assert_allclose(price[new], p["open"][j, s], rtol=1.e-12)
                assert np.all(init[new] | ((p["flag"][j, s] & SELL) != 0))
                atr[new] = p["atr"][u+1, s] * p["close"][u, s]
                dates = u[None, :] - np.arange(20)[:, None]
                valid = (p["flag"][dates, s] & VALID) != 0
                peak = np.where(valid, p["close"][dates, s], 0.).max(axis=0)
                level[new] = np.maximum(peak, price[new])
            active = np.concatenate([active[~restore], new])
            if not len(active):
                continue
            ids = stock[active]
            rank = hist[t - begin, ids]
            c = p["close"][j-5:j+1, ids]
            ok = (p["flag"][j-5:j+1, ids] & VALID) != 0
            base_request[active] = rank > .5
            # The original buy signal has priority. No added trade on a tied date.
            tests = confirmations(c, ok, rank, t - sold[active], price[active], atr[active],
                                  level[active], five[t], inc[t], panic[t])
            req = np.stack([tests[key] for key in RULES])
            req &= ~init[active] & ~base_request[active] & (fill[:, active] < 0)
            first[:, active] = np.where(req & (first[:, active] < 0), t, first[:, active])
            request[:, active] = req
            holding = fill[:, active] >= 0
            bottom[:, active] = np.minimum(bottom[:, active], np.where(holding, c[-1], np.inf))
        del p, hist
    assert np.all(np.isfinite(atr)) and (atr >= 0).all()
    np.testing.assert_array_equal(baseline, d.back.to_numpy())
    closed = d.closed.to_numpy()
    np.testing.assert_allclose(base_price[closed], d.in_price.to_numpy()[closed], rtol=1.e-12)
    base_price[active] = np.load(PANEL, mmap_mode="r")["close"][stop-1, stock[active]]
    assert np.all(np.isfinite(base_price)) and np.all(base_price > 0)
    hit = fill >= 0
    assert np.all(~hit | ((fill < baseline) & (fill > sold) & (fill > first) & (first >= sold)))
    assert np.all(~hit | np.isfinite(bottom)) and not hit[:, init].any()
    d["base_end"] = base_price
    d["atr"] = atr
    d["level"] = level
    d["baseline_move"] = base_price / price - 1
    d["kind"] = np.char.add(np.where(init, "initial", "sold"), np.where(closed, "_closed", "_pending"))
    return first, fill, paid, bottom, blocked


def verify_thaw(d, days, lo, x):
    """Independently replay only broad-recovery dates in the original, frozen intervals."""
    cal = pd.read_csv(REPORTS / "factor_increment_20261127/calendar.csv",
                      usecols=["inc", "below"], float_precision="round_trip")
    idx = np.load(OLD / "index.npy", mmap_mode="r")[:, 0]
    offset = len(cal) - len(idx)
    first = np.full(len(x), -1)
    fill = first.copy()
    blocked = np.zeros(len(x), int)
    for t in np.flatnonzero(cal.inc.to_numpy()[:len(days)] >= .8):
        if t <= lo or max(cal.below.iloc[t-5:t]) < .8:
            continue
        active = np.flatnonzero((~d.initial) & (d.sold <= t) & (d.back > t) & (fill < 0))
        if not len(active):
            continue
        ids = d.s.to_numpy()[active]
        m = np.prod(1 + idx[t-4-offset:t+1-offset])
        score = np.load(OLD / "history.npy", mmap_mode="r")[t-lo, ids, 2]
        bars = np.load(PANEL, mmap_mode="r")[t-5:min(t+2, len(days)), ids]
        ok = ((bars["flag"][[0, 4, 5]] & VALID) != 0).all(axis=0)
        cl = bars["close"]
        order = ok & (score > .10) & (score <= .50) & (cl[5] > cl[4]) & (cl[5] / cl[0] > m)
        event = active[order]
        first[event] = np.where(first[event] < 0, t, first[event])
        if t+1 < len(days):
            good = (bars["flag"][6, order] & BUY) != 0
            blocked[event] += ~good
            fill[event[good]] = t + 1
            np.testing.assert_allclose(x.paid.to_numpy()[event[good]], bars["open"][6, order][good])
    np.testing.assert_array_equal(first, x.first_extra)
    np.testing.assert_array_equal(fill, x.fill)
    np.testing.assert_array_equal(blocked, x.blocked)
    print("Matched all thaw signals, blocked orders, fills and purchase prices.")


def events(d, days, first, fill, paid, bottom, blocked):
    """All realized labels are calculated here, after the orders have been decided."""
    result = d[["symbol", "s", "signal", "sold", "back", "kind", "period", "year",
                "exit_price", "base_end", "baseline_move", "level", "atr"]].copy()
    result["first_extra"] = first
    result["blocked"] = blocked
    result["fill"] = fill
    result["paid"] = paid
    for field in ("signal", "sold", "back", "first_extra", "fill"):
        t = result[field].to_numpy()
        result[field + "_day"] = np.where((t >= 0) & (t < len(days)), days[t.clip(0, len(days)-1)], "")
    result["accepted_signal_day"] = np.where(fill >= 0, days[(fill-1).clip(0)], "")
    result["wait"] = np.where(fill >= 0, fill - d.sold, np.nan)
    result["new_move"] = np.where(fill >= 0, paid/d.exit_price-1, d.baseline_move)
    # Open intervals are marked at the last close, with liquidation cost. No phantom original fill.
    result["shares"] = np.where(d.closed, d.base_end / paid - 1, np.nan)
    result["mark"] = np.where(~d.closed, d.base_end / paid * FEE_FACTOR - 1, np.nan)
    result["worst_close"] = np.where(fill >= 0, bottom / paid - 1, np.nan)
    return result


def summarize(a):
    hit = a.fill >= 0
    v = a[hit]
    size = dict(n=len(a), prompted=int((a.first_extra >= 0).sum()), attempted=int(
                ((a.first_extra >= 0) & ((a.blocked > 0) | hit)).sum()),
                blocked_orders=int(a.blocked.sum()), blocked_events=int((a.blocked > 0).sum()),
                early=int(hit.sum()), dates=int(v.fill.nunique()), symbols=int(v.s.nunique()),
                delay=float(v.wait.mean()), to_fill=float((v.fill-v.first_extra).mean()),
                underwater10=int((v.worst_close <= -.1).sum()))
    if a.kind.iloc[0].endswith("_pending"):
        return size | dict(mark_mean=v.mark.mean(), mark_median=v.mark.median(),
                           mark_down10=int((v.mark <= -.10).sum()))
    x = v.shares
    g = np.log1p(x)
    daily = g.groupby(v.fill).agg(["sum", "count", "mean"])
    mx = daily["sum"].idxmax() if len(daily) > 1 else None
    remove = g[v.fill != mx] if mx is not None else g.iloc[:0]
    old, new = a.baseline_move, a.new_move
    saved = (old <= -.10) & hit
    if a.kind.iloc[0] == "sold_closed":
        # Preserve only protection within each original winning exit, not gains elsewhere.
        base_log = np.log(FEE_FACTOR) - np.log1p(old)
        alt_log = np.log(FEE_FACTOR) - np.log1p(new)
        saved_log = base_log.clip(lower=0)
        kept = np.minimum(saved_log, alt_log.clip(lower=0))
        loss0 = -base_log.clip(upper=0).sum()
        loss1 = -alt_log.clip(upper=0).sum()
        size.update(protection_old=saved_log.sum(), protection_kept=kept.sum(),
                    protection_fraction=kept.sum()/saved_log.sum() if saved_log.sum() else np.nan,
                    avoid10_fraction=((old <= -.10) & (new <= -.10)).sum()/(old <= -.10).sum()
                    if (old <= -.10).any() else np.nan,
                    lost_log_old=loss0, lost_log_new=loss1,
                    lost_log_reduction=1-loss1/loss0 if loss0 else np.nan,
                    miss10_old=int((old > .10).sum()), miss10_new=int((new > .10).sum()),
                    miss50_old=int((old > .50).sum()), miss50_new=int((new > .50).sum()))
        np.testing.assert_allclose((alt_log - base_log).sum(), g.sum(), atol=1.e-10)
    return size | dict(better=int((x > 1.e-10).sum()), worse=int((x < -1.e-10).sum()),
              worse10=int((x <= -.10).sum()), better10=int((x >= .10).sum()),
              bad_rate=float((x < -1.e-10).mean()), bad10_rate=float((x <= -.10).mean()),
              cheap10_old=int((old <= -.10).sum()), cheap10_hurt=int((saved & (a.shares < -1.e-10)).sum()),
              cheap10_lost=int((saved & (new > -.10)).sum()),
              miss20_old=int((old > .20).sum()), miss20_new=int((new > .20).sum()),
              rescued20=int(((old > .20) & (new <= .20)).sum()),
              added20=int(((old <= .20) & (new > .20)).sum()),
              mean=x.mean(), median=x.median(), geometric=np.exp(g.mean()) - 1,
              all_geometric=np.exp(g.sum()/len(a)) - 1, date_geo=np.exp(daily["mean"].mean()) - 1,
              drop_top_geo=np.exp(remove.mean()) - 1, best_day=mx)


def write_summary(stage, sold, res):
    lines = ["# 卖出后提前回补，原窗口对照", "",
             "开发期只保留 thaw 作账户对照。价格比较均取下一开盘实际可成交价。结果不含后续新卖点，不能代替账户收益。", "",
             "| 告警期 | 方案 | 实卖已恢复 | 提前 | 买贵 | 少至少一成股数 | 期间一度跌一成 | 提前段股数几何增量 | 避险保留 | 避开一成跌幅保留 | 卖飞对数损失减少 | 卖飞超两成前→后 |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    names = {"early": "2019–2023", "review": "2024 起", "boundary": "跨期", "all": "全段"}
    for group in ("early", "review", "boundary", "all", *map(str, range(2019, 2027))):
        if stage == "early" and group == "all":
            continue
        for r in sold[sold.group == group].itertuples():
            if group not in ("early", "review") and r.rule != "thaw":
                continue
            lines.append(f"| {names.get(group,group)} | {r.rule} | {r.n} | {r.early} | {r.worse:.0f} | "
                         f"{r.worse10:.0f} | {r.underwater10} | {r.geometric:+.3%} | {r.protection_fraction:.2%} | "
                         f"{r.avoid10_fraction:.2%} | {r.lost_log_reduction:+.2%} | {r.miss20_old:.0f} → {r.miss20_new:.0f} |")
    cutoff = ("截至 2023 年末，原规则尚未恢复的窗口单列，未引用 2024 年及以后成交结果。"
              if stage == "early" else
              "跨期按原告警在 2024 年前且原恢复未在 2023 年末前完成划分。各年排除跨期，合计含跨期。2026 年截至 11 月 27 日。")
    lines.extend(["", cutoff, "",
                  "买贵指原恢复开盘更低。少至少一成股数指原恢复开盘价比提前买价至少低 10%。期间一度跌一成从提前成交日收盘计至原恢复前最后一次收盘。", "",
                  "## 冻结对照 thaw 的成交与集中度", ""])
    for group in ("early", "review", "boundary"):
        for r in sold[(sold.group == group) & (sold.rule == "thaw")].itertuples():
            lines.append(f"- {names[group]} 触发 {r.prompted} 段，因交易限制共受阻 {r.blocked_orders} 次。"
                         f"{r.early} 次提前买入分布于 {r.dates} 个交易日。"
                         f"平均在卖出后第 {r.delay:.1f} 个市场日买回。"
                         f"按买入日等权几何增量 {r.date_geo:+.3%}，剔除贡献最大日后按笔几何增量 {r.drop_top_geo:+.3%}。"
                         f"原避开一成跌幅的 {r.cheap10_old:.0f} 段中，{r.cheap10_lost:.0f} 段失去该幅度保护。")
    lines.extend(["", "## 首次暂缓及尚未恢复的窗口", ""])
    for r in res[(res.rule == "thaw") & (res.group == "all") & (res.kind != "sold_closed")].itertuples():
        group = {"initial_closed": "首次暂缓已恢复", "initial_pending": "首次暂缓仍未恢复",
                 "sold_pending": "实卖后尚未恢复"}[r.kind]
        info = f"- {group}共 {r.n} 段，其中提前买回 {r.early} 段。"
        if r.kind == "sold_pending" and r.early > 0:
            info += f"这些提前买回段按期末收盘估值并计双边费用，较留现金平均 {r.mark_mean:+.2%}，中位 {r.mark_median:+.2%}，其中 {r.mark_down10:.0f} 段浮亏至少 10%。尚未完成的窗口不计入上表。"
        lines.append(info)
    (OUT / f"{stage}_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(stage):
    OUT.mkdir(parents=True, exist_ok=True)
    days, lo, _, d, five, inc, panic = tape(stage)
    ans = simulate(days, lo, d, five, inc, panic)
    fn = lambda suffix: OUT / f"{stage}_{suffix}.csv"
    totals = d.groupby(["kind", "period"]).size().reset_index(name="n")
    totals.to_csv(fn("counts"), index=False)
    print(totals.to_string(index=False))
    rows = []
    for i, key in enumerate(RULES):
        x = events(d, days, *(z[i] for z in ans))
        if key == "thaw":
            verify_thaw(d, days, lo, x)
        pq.write_table(pa.Table.from_pandas(x, preserve_index=False, nthreads=1),
                       OUT / f"{stage}_{key}.parquet", row_group_size=4096)
        for kind, sub in x.groupby("kind"):
            # Calendar years in the pre-2024 study exclude every window spanning the split.
            within = sub[sub.period != "boundary"]
            groups = [("all", sub), *sub.groupby("period"), *within.groupby("year")]
            for tag, a in groups:
                rows.append(dict(rule=key, kind=kind, group=str(tag), **summarize(a)))
    res = pd.DataFrame(rows)
    res.to_csv(fn("stats"), index=False, encoding="utf-8-sig")
    sold = res[res.kind == "sold_closed"]
    print(sold[sold.group.isin(["early", "review", "boundary"])][
        ["group", "rule", "n", "early", "worse", "worse10", "rescued20", "added20",
         "mean", "geometric", "date_geo", "drop_top_geo"]].round(5).to_string(index=False))
    if stage == "review":
        old = pd.read_csv(OLD / "price_windows.csv").iloc[0]
        test = sold[(sold.rule == "atr1") & (sold.group == "all")].iloc[0]
        for left, right in [("n", "n"), ("early", "early"), ("better", "saved"), ("worse", "cost"),
                            ("geometric", "geometric"), ("mean", "net"), ("rescued20", "no_longer_over20"),
                            ("added20", "new_over20")]:
            np.testing.assert_allclose(test[left], old[right], atol=1.e-12)
        check = pd.read_csv(OUT / "early_stats.csv")
        fields = ["early", "worse", "better", "miss20_new", "geometric", "date_geo", "mean"]
        np.testing.assert_allclose(check[(check.kind == "sold_closed") & (check.group == "early")][fields],
                                   sold[sold.group == "early"][fields], atol=1.e-12)
        print("Reconciled original buys, historical atr1 control and 2023 cutoff.")
    write_summary(stage, sold, res)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("early", "review"), required=True)
    with study_command(OUT):
        run(parser.parse_args().stage)
