"""A single predeclared individual upper-quartile recovery exception. Local data only."""
from __future__ import annotations

import argparse
from guard_data import Market, reference, np, pd, OUT as REPORT, study_command, RESET, FLOOR, BUY, FEE
from guard_ops import make, paired_stats
from guard_accounts import replay, stats, inference, match_original
import pyarrow as pa
import pyarrow.parquet as pq

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
OUT = REPORT / "reentry/personal"
WINDOW, MINIMUM = 250, 120


def history(m, t, assets):
    """C ranks on [t-250,t), without filling gaps or using today's rank."""
    start = max(m.e0, t - WINDOW)
    if start >= m.c0:
        return m.new[start-m.c0:t-m.c0, assets]
    if t <= m.c0:
        return m.past[start-m.e0:t-m.e0, assets]
    return np.concatenate((m.past[start-m.e0:, assets], m.new[:t-m.c0, assets]))


def quartile(hist):
    n = np.isfinite(hist).sum(axis=0)
    q = np.full(len(n), np.nan)
    good = np.flatnonzero(n >= MINIMUM)
    if len(good):
        order = np.sort(hist[:, good], axis=0)
        q[good] = order[(3*n[good]+3)//4-1, np.arange(len(good))]
    return n, q


def decisions(m, b):
    """Day-by-day, with a separate baseline state. Back dates used for auditing only."""
    assert b.delay == 0 and not b.strict
    tape = b.tape
    s, signal, sold, initial = (tape[k].to_numpy() for k in ("s", "signal", "sold", "initial"))
    assert np.all(np.diff(sold) >= 0)
    n = len(s)
    first_signal = np.full(n, -1, int)
    blocked = np.zeros(n, int)
    base_back = np.full(n, b.hi, int)
    new_back = base_back.copy()
    alert_n, fill_n = np.zeros(n, int), np.zeros(n, int)
    alert_q, fill_q, fill_rank = (np.full(n, np.nan) for _ in range(3))
    # This characterization is only for the ex-ante subgroup, not an entry filter.
    for u, group in tape.groupby("signal"):
        i = group.index.to_numpy()
        alert_n[i], alert_q[i] = quartile(history(m, int(u), s[i]))
    active = np.empty(0, int)
    for t in range(b.lo + 1, b.hi):
        left, right = sold.searchsorted([t, t+1])
        active = np.r_[active, np.arange(left, right)]
        if not len(active):
            continue
        ids = s[active]
        rank = m.rank(t, ids)
        base_request = rank > RESET
        consider = (~initial[active] & (new_back[active] == b.hi)
                    & (rank > FLOOR) & (rank <= RESET))
        ix = active[consider]
        if len(ix):
            c = rank[consider]
            hist = history(m, t, s[ix])
            counts = np.isfinite(hist).sum(axis=0)
            lower = (hist < c).sum(axis=0)
            extra = (counts >= MINIMUM) & (4 * lower >= 3 * counts)
            events = ix[extra]
            first_signal[events] = np.where(first_signal[events] < 0, t, first_signal[events])
            if len(events) and t + 1 < b.hi:
                free = (m.flag[t+1, s[events]] & BUY) > 0
                blocked[events] += ~free
                enter = events[free]
                fill_n[enter], fill_q[enter] = quartile(hist[:, extra][:, free])
                fill_rank[enter] = c[extra][free]
                new_back[enter] = t+1
        if t + 1 < b.hi:
            restore = base_request & ((m.flag[t+1, ids] & BUY) > 0)
            matched = active[restore]
            base_back[matched] = t+1
            new_back[matched] = np.minimum(new_back[matched], t+1)
            active = active[~restore]
    np.testing.assert_array_equal(base_back, tape.back)
    earlier = new_back < base_back
    assert np.all(~earlier | ((first_signal >= sold) & (first_signal < new_back)))
    assert not np.any(earlier & initial)
    assert np.all(fill_n[earlier] >= MINIMUM)
    assert np.all(fill_q[earlier] < RESET)
    assert np.all(fill_rank[earlier] > np.maximum(FLOOR, fill_q[earlier]))
    assert np.all(fill_rank[earlier] <= RESET)
    assert np.all(m.valid(new_back[earlier] - 1, s[earlier]))
    assert np.all((m.flag[new_back[earlier], s[earlier]] & BUY) != 0)
    assert np.all((first_signal < 0) | earlier | (blocked > 0) | (first_signal == b.hi - 1))
    return pd.DataFrame(dict(alert_n=alert_n, alert_q=alert_q, low_at_alert=alert_q < RESET,
                             first_signal=first_signal, blocked=blocked, alt_back=new_back, earlier=earlier,
                             fill_n=fill_n, fill_q=fill_q, fill_rank=fill_rank))


def verify_quartile():
    for n in (0, 119, 120, 121, 122, 123, 124, 249, 250):
        values = np.array([.09, .10, .11, .30, .45, .5, .55, np.nan], dtype=np.float32)
        arr = np.full((250, len(values)), np.nan, np.float32)
        arr[:n] = np.resize(np.array([.1, .1, .3, .5], dtype=np.float32), n)[:, None]
        count, q = quartile(arr)
        event = (count >= MINIMUM) & (4*(arr < values).sum(axis=0) >= 3*count)
        np.testing.assert_array_equal(event, values > q)
        if n >= MINIMUM:
            np.testing.assert_array_equal(q, np.quantile(arr[:n], .75, axis=0, method="inverted_cdf"))


def event_metrics(m, b, base, alt, v):
    d = b.tape
    sold = ~d.initial.to_numpy()
    closed = sold & d.closed.to_numpy()
    low = v.low_at_alert.to_numpy()
    hit = v.earlier.to_numpy()
    masks = {"all": closed, "low_at_alert": closed & low, "other_at_alert": closed & ~low,
             "advanced": closed & hit, "low_advanced": closed & low & hit}
    for yr in d.year.unique():
        masks[str(yr)] = closed & (d.year.to_numpy() == yr)
    rows = []
    for label, mask in masks.items():
        if not mask.any():
            continue
        use = mask & hit
        row = paired_stats(d, base, alt, mask=mask)
        worse10 = alt.delta <= np.log(.9)
        ahead = d.back.to_numpy() - alt.back
        row.update(group=label, names=int(d.s[mask].nunique()), earlier=int(use.sum()),
                   saved_days_mean=float(ahead[use].mean()) if use.any() else np.nan,
                   geo=np.expm1(alt.delta[mask].mean()),
                   advanced_geo=np.expm1(alt.delta[use].mean()) if use.any() else np.nan,
                   fewer10=int((use & worse10).sum()), lost_good=int((mask & (base.log > 0) & (alt.log <= 0)).sum()),
                   blocked=int(v.blocked[mask].sum()), first_extra=int((v.first_signal[mask] >= 0).sum()))
        for k in (20, 50):
            subset = mask & (base.change >= k/100-1.e-10)
            row["large%d_log_gain" % k] = alt.delta[subset].sum()
            row["large%d_affected" % k] = int((use & subset).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def account_metrics(b, anchor, trial, v):
    affected = np.isin(b.s, b.tape.s[v.earlier])
    masks = {"initial": b.cohort, "initial_affected": b.cohort & affected,
             "all": b.s >= 0, "affected": affected, "later": ~b.cohort & (anchor.years >= 2)}
    output = []
    for label, mask in masks.items():
        if mask.any():
            row = stats(anchor[mask], trial[mask], label)
            row.update(earlier_accounts=int((mask & affected).sum()),
                       diff_annual=row["annual"]-row["base_ann"], diff_dd=row["dd"]-row["base_dd"])
            output.append(row)
    return pd.DataFrame(output)


def diagnostics(b, alt):
    d = b.tape
    sold = ~d.initial.to_numpy()
    closed = d.closed.to_numpy()
    hit = alt.chosen
    out = []
    for name, mask in {"closed": sold & closed, "pending": sold & ~closed, "all": sold}.items():
        use = mask & hit
        x = alt.delta[use]
        row = dict(group=name, n=int(mask.sum()), changed=int(use.sum()), delta=x.sum(),
                   geo=np.expm1(x.mean()) if len(x) else np.nan, good=int((x>1.e-10).sum()),
                   bad=int((x< -1.e-10).sum()), initial=int((~sold & {"closed": closed, "pending": ~closed, "all": True}[name]).sum()))
        if len(x):
            t = alt.back[use] - 1 - b.lo
            k = b.hi - b.lo
            estimate = inference(np.bincount(t, weights=x, minlength=k),
                                 np.bincount(t, minlength=k).astype(float), boots=2000)
            row.update({f"test_{name}": value for name, value in estimate.items()})
        out.append(row)
    return pd.DataFrame(out)


def persist(frame, period, label):
    prefix = OUT / f"{period}_{label}"
    if label in ("accounts", "events"):
        pq.write_table(pa.Table.from_pandas(frame, preserve_index=False, nthreads=1),
                       prefix.with_suffix(".parquet"), row_group_size=4096)
    else:
        frame.to_csv(prefix.with_suffix(".csv"), index=False, encoding="utf-8-sig")


def report():
    lines = ["# 以个股历史上四分位补充恢复条件", "",
             "三个独立起止期都减少了部分大涨卖飞，也都损害了原有避险和期初账户表现。保留原恢复线。"
             "开发期后未更换门槛，全程只用于与旧账对账，不能和前面三段相加。", "",
             "此前 250 个交易日有至少 120 个有效 C 分位，且上四分位低于 50% 时，"
             "允许当天分位严格高于个股上四分位和市场 10% 线后，于次开尝试提前买回。原恢复线始终生效。"
             "开盘受阻逐日重验，首次暂缓无例外。每边 0.1% 成本。", ""]
    periods = {"dev": "开发期 2019—2023", "late": "较晚期 2024 至 2026-11-27",
               "early": "较早期 2014—2018", "full": "原连续账 2019 至 2026-11-27"}
    for code, label in periods.items():
        def load_csv(kind):
            return pd.read_csv(OUT / f"{code}_{kind}.csv").set_index("group")
        windows, accounts, tests = (load_csv(k) for k in ("windows", "account_summary", "inference"))
        cols = ["initial", "closed", "low_at_alert", "span", "change"]
        data = pq.ParquetFile(OUT / f"{code}_events.parquet").read(
            columns=cols, use_threads=False).to_pandas(use_threads=False)
        complete = data[~data.initial & data.closed]
        low = complete[complete.low_at_alert]
        rest = complete[~complete.low_at_alert]
        a = windows.loc["all"]
        assert len(complete) == a.n and len(low) == windows.loc["low_at_alert", "n"]
        assert a.up20_before-a.up20_saved+a.up20_new == a.up20
        assert a.up50_before-a.up50_saved+a.up50_new == a.up50
        lines.extend([f"## {label}", "",
             f"告警时长期低分的已恢复实卖窗口，原等待中位数 {low.span.median():g} 个市场日，"
             f"卖飞至少 20% 占 {(low.change >= .2 - 1.e-10).mean():.1%}。"
             f"其余窗口（含历史不足）分别为 {rest.span.median():g} 日和 {(rest.change >= .2 - 1.e-10).mean():.1%}。", "",
             "| 已恢复实卖分组 | 窗口 | 提前 | 买贵 | 少一成以上股数 | 卖飞≥20% 前→后 | 卖飞≥50% 前→后 | 正对数保护保留 | 避跌一成保留 | 提前段股数几何增量 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for key, name in (("all", "全部"), ("low_at_alert", "告警时长期低分"),
                          ("other_at_alert", "其余"), ("advanced", "实际提前"),
                          ("low_advanced", "长期低分且提前")):
            r = windows.loc[key]
            lines.append(f"| {name} | {r.n:.0f} | {r.earlier:.0f} | {r.worse:.0f} | {r.fewer10:.0f} | "
                         f"{r.up20_before:.0f} → {r.up20:.0f} | {r.up50_before:.0f} → {r.up50:.0f} | "
                         f"{r.protection:.2%} | {r.keep10:.2%} | {r.advanced_geo:+.2%} |")
        lines.extend(["", f"卖飞 20% 这条线上挽回 {a.up20_saved:.0f} 段，新增 {a.up20_new:.0f} 段。"
                      f"50% 线上挽回 {a.up50_saved:.0f} 段，新增 {a.up50_new:.0f} 段。"
                      f"原卖飞总对数损失减少 {a.pain_reduction:.2%}。"
                      f"原避跌一成的 {a.down10_before:.0f} 段中有 {a.down10_lost:.0f} 段失去这层保护。"
                      f"提前段平均少等 {a.saved_days_mean:.1f} 个交易日。", "",
                      "| 单股账户 | 户数 | 年化中位数前→后 | 最大收盘回撤幅度中位数前→后 | 期末跑赢原版 | 期末落后原版 |",
                      "|---|---:|---:|---:|---:|---:|"])
        for key, name in (("initial", "期初"), ("initial_affected", "期初且提前过"),
                          ("affected", "全部提前过的账户")):
            r = accounts.loc[key]
            lines.append(f"| {name} | {r.n:.0f} | {r.base_ann:.2%} → {r.annual:.2%} | "
                         f"{-r.base_dd:.2%} → {-r.dd:.2%} | {r.beat:.2%} | {r.lose:.2%} |")
        pending = tests.loc["pending"]
        check = tests.loc["closed"]
        lines.extend(["", f"首次暂缓 {tests.loc['all','initial']:.0f} 段沿用原规则。"
                      f"原实卖未恢复 {pending.n:.0f} 段中提前恢复 {pending.changed:.0f} 段，"
                      f"这些提前段按期末收盘扣费估值相对现金的几何增量 {pending.geo:+.2%}，仅计入账户。", "",
                      f"按提前决定日聚合，已完成提前段平均对数股数增量 {check.test_effect:+.4f}，"
                      f"Newey–West 120 日滞后 95% 区间 [{check.test_lo:+.4f}, {check.test_hi:+.4f}]，"
                      f"循环区块重抽区间 [{check.test_boot_lo:+.4f}, {check.test_boot_hi:+.4f}]。"
                      f"剔除正贡献最大日后为 {check.test_drop_best:+.4f}。", ""])
    lines.extend(["## 解释边界", "",
                  "低分组在告警日划定，实际条件每天更新。实际提前分组只有事后才能完整统计。"
                  "大涨按原买回开盘相对卖价判定，途中冲高后回落的情形不一定计入。分组保留率不能直接相加。"
                  "候选沿用原账户时钟，忽略原虚拟账户空仓时的额外卖出，不代表提前回补后重新放开所有风险卖单的表现。"
                  "各期含当时已知的历史分位，2014 年初尚无 120 日预热。"
                  "独立单股全仓、前复权、现金无息，未含整手、冲击和真实挂单。入账依照原版过滤复权存疑股票。"
                  "反复使用同一历史，这项附加检验未做全研究多重比较校正。"])
    (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(period):
    OUT.mkdir(exist_ok=True, parents=True)
    verify_quartile()
    m = Market()
    b = reference(m, period)
    base = make(m, b, "base", mask=np.zeros(len(b.tape), bool))
    v = decisions(m, b)
    alt = make(m, b, "own_q75", back=v.alt_back.to_numpy(), mask=v.earlier.to_numpy(), action="restore")
    anchor, _ = replay(m, b, base, fee=FEE)
    if period == "full":
        match_original(anchor)
    trial, _ = replay(m, b, alt, fee=FEE)
    # Reconcile terminal value independently for initial and later entrants.
    counts = np.bincount(np.searchsorted(b.s, b.tape.s), weights=alt.delta, minlength=len(b.s))
    np.testing.assert_allclose(np.log1p(trial.ret)-np.log1p(anchor.ret), counts, atol=1.e-9)
    cases = event_metrics(m, b, base, alt, v)
    accounts = account_metrics(b, anchor, trial, v)
    check = diagnostics(b, alt)
    audit = pd.concat([b.tape, v], axis=1).assign(
        symbol=m.symbol[b.tape.s], delta=alt.delta, old_log=base.log, alt_log=alt.log,
        new_change=alt.change, alert_date=m.days[b.tape.signal], sale_date=m.days[b.tape.sold],
        first_date=np.where(v.first_signal >= 0, m.days[np.maximum(0, v.first_signal)], ""),
        base_date=np.where(b.tape.closed, m.days[np.minimum(b.hi-1, b.tape.back)], ""),
        extra_date=np.where(v.earlier, m.days[np.minimum(b.hi-1, v.alt_back)], ""))
    both = pd.concat([anchor, trial], ignore_index=True)
    both["symbol"] = m.symbol[both.s]
    for name, frame in [("windows", cases), ("account_summary", accounts), ("inference", check),
                        ("events", audit), ("accounts", both)]:
        persist(frame, period, name)
    print(period, "excluded", b.excluded, "initial_skips", int(b.tape.initial.sum()), flush=True)
    print(cases[["group", "n", "earlier", "better", "worse", "fewer10", "up20_before", "up20",
                 "up50_before", "up50", "protection", "keep10", "pain_reduction", "advanced_geo"]]
          .round(5).to_string(index=False), flush=True)
    print(accounts[["group", "n", "earlier_accounts", "base_ann", "annual", "base_dd", "dd",
                    "annual_gap", "beat", "lose", "deepened"]].round(5).to_string(index=False), flush=True)
    print(check[["group", "n", "changed", "delta", "geo", "test_lo", "test_hi", "test_p"]]
          .round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--period", choices=("dev", "early", "late", "full", "summary"), required=True)
    with study_command(OUT):
        period = parser.parse_args().period
        if period == "summary":
            report()
        else:
            run(period)
