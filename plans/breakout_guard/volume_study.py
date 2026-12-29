"""Exploratory close-time volume gates on fixed historical exits. No account replay."""
import argparse
import os
from pathlib import Path
import sys

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
            "ARROW_NUM_THREADS"):
    os.environ[key] = "1"
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "plans" / "stock_skill")]
from app_layer.research_storage import study_command
from skills_data import Study, OUT as LEGACY, TURNS, BUY_C, VALID, JUMP, SELL, np, pd
import pyarrow as pa
import pyarrow.parquet as pq

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
OUT = LEGACY.parent / "breakout_guard_20261127" / "volume"
FEE = .001


def read_ledger(first, stop):
    """No post-cutoff cash endpoint is used for the corresponding phase."""
    p = LEGACY / "recovery_intervals.parquet"
    base = [("initial", "=", False), ("signal", ">=", first), ("sold", "<", stop)]
    keys = ["s", "signal"]
    def read(columns, where):
        return pq.read_table(p, columns=keys + columns, filters=where, use_threads=False).to_pandas(
            use_threads=False)
    sold = read(["sold", "exit_price", "sell_rank"], base)
    back = read(["back", "change", "gain", "share_ratio"], base + [("back", "<", stop), ("closed", "=", True)])
    x = sold.merge(back, how="left", on=keys, validate="one_to_one").sort_values(keys).reset_index(drop=True)
    assert (x.sell_rank <= .1).all() and (x.sold > x.signal).all()
    assert (x.sold < x.signal+20).all()
    return x


def inputs(q, x, stop):
    """Only use windows ending at signal t for features. Read memory maps in blocks."""
    chunks = []
    for begin in range(0, q.S, 64):
        part = x[(x.s >= begin) & (x.s < begin+64)]
        if part.empty:
            continue
        s = part.s.to_numpy()
        t = part.signal.to_numpy()
        ss = s[:, None]
        tt = t[:, None] - np.arange(21)
        # Unmap between stock blocks to keep the process working set small.
        bars = np.load(q.bars.filename, mmap_mode="r")[ss, tt]
        assert ((bars["flag"][:, :6] & VALID) != 0).all()
        c = bars["cl"]
        o = bars["op"][:, 0]
        v = np.load(q.f.filename, mmap_mode="r")["vol"][ss, tt[:, :6]].astype(float)
        low, high = np.load(TURNS / "ranges.npy", mmap_mode="r")[s, t].astype(float).T
        flag = bars["flag"]
        limit = ((flag & (VALID | BUY_C | JUMP)) == VALID)
        span = high-low
        pos = np.divide(c[:, 0]-low, span, out=np.full(len(s), .5), where=span > 1.e-7)
        body = np.divide(c[:, 0]-o, span, out=np.zeros(len(s)), where=span > 1.e-7)
        valid20 = ((flag[:, 1:] & VALID) > 0).all(1)
        out = pd.DataFrame(dict(
            limit=limit[:, 0], prev_limit=limit[:, 1:6].any(1), chain=limit[:, :6].sum(1),
            locked=span <= 1.e-7, vol=v[:, 0], prev_vol=v[:, 1:6].mean(1),
            pos=pos.clip(0., 1.), body=body.clip(-1., 1.), day=c[:, 0]/c[:, 1]-1,
            r5=c[:, 0]/c[:, 5]-1, rel5=c[:, 0]/c[:, 1:6].max(1),
            rel20=np.where(valid20, c[:, 0]/c[:, 1:].max(1), np.nan),
            vol_up=np.sum(np.where(c[:, :5] > c[:, 1:6], v[:, :5], 0.), 1)/v[:, :5].sum(1),
            prev_spike=(v[:, 1:6] >= 2).any(1), vol5=v[:, :5].mean(1),
            since_up=(((c[:, :5] > c[:, 1:6]) & (v[:, :5] >= 1.5))).sum(1)
        ), index=part.index)
        chunks.append(out)
    z = pd.concat(chunks).sort_index()
    assert x.index.equals(z.index)
    assert (x.signal < stop).all()
    return z


def groups(z):
    """Positive gates are hypothetical skips. Sell-pressure diagnostics included as controls."""
    light = z.vol < 1.
    large = z.vol >= 2.
    thrust = (z.body >= .5) & (z.pos >= .8) & (z.day > 0)
    supply = (z.pos <= .5) | (z.body <= 0)
    breakout = z.rel20 > 1.
    tight = (z.r5 > 0) & (z.rel5 >= .97) & (z.vol < .8*z.prev_vol)
    cool = light & ~z.limit & ~z.prev_limit
    return {
        "all": z.vol.notna() | z.vol.isna(),
        "quiet_high": cool & (z.rel20 >= .95),
        "quiet_break": cool & breakout,
        "limit": z.limit, "limit_one_price": z.limit & z.locked,
        "limit_light": z.limit & light, "limit_moderate": z.limit & ~light & ~large,
        "limit_loud": z.limit & large, "limit_repeat": z.limit & z.prev_limit,
        "limit_fresh": z.limit & ~z.prev_limit, "after_limit": ~z.limit & z.prev_limit,
        "light": light, "moderate": ~light & ~large, "loud": large,
        "loud_stall": large & supply, "loud_thrust": large & thrust,
        "mod_thrust": ~light & ~large & thrust, "light_thrust": light & thrust,
        "new_high": breakout, "new_high_quiet": breakout & (z.vol < 1.5),
        "new_high_loud": breakout & large, "new_high_strong": breakout & (z.pos >= .8),
        "new_high_controlled": breakout & (z.pos >= .8) & (z.vol < 2.),
        "new_high_no_limit": breakout & (z.pos >= .8) & ~z.limit & ~large,
        "tight": tight, "tight_after_spike": tight & z.prev_spike,
        "tight_after_limit": tight & z.prev_limit, "tight_red": tight & (z.day < 0),
        "up_volume": (z.vol_up >= .8) & (z.r5 > 0),
        "volume_climb": (z.since_up >= 3) & (z.pos >= .8),
        "volume_dry": z.vol5 < 1., "volume_hot": z.vol5 >= 2.,
    }


def labels(q, x, stop):
    """Match stock_skill.standalone except for no fabricated sale on blocked opens."""
    s = x.s.to_numpy()
    sale = x.sold.to_numpy()
    signal = x.signal.to_numpy()
    assert (q.bars["flag"][s, sale] & SELL).all()
    np.testing.assert_allclose(q.bars["op"][s, sale], x.exit_price)
    np.testing.assert_allclose(-x.gain, (1+x.change)*(1+FEE)-(1-FEE), equal_nan=True)
    np.testing.assert_allclose(1/x.share_ratio, (1+x.change)*(1+FEE)/(1-FEE), equal_nan=True)
    rows = {"cash": x.change.to_numpy()}
    for h in (20, 60):
        end = signal+h
        use = (end < stop) & (sale == signal+1)
        u = s[use]
        e = end[use]
        stale = (q.bars["flag"][u, e] & VALID) == 0
        while stale.any():
            e[stale] -= 1
            assert (e >= sale[use]).all()
            stale = (q.bars["flag"][u, e] & VALID) == 0
        y = np.full(len(x), np.nan)
        y[use] = q.bars["cl"][u, e]/x.exit_price.to_numpy()[use]-1
        rows[f"d{h}"] = y
    return rows


def compare(y, t, tests, horizon, period):
    """Measure a hypothetical skipped sale vs all eligible and same-day matched exits."""
    ok = np.isfinite(y)
    a = y[ok]
    day = t[ok]
    cost = (1+a)*(1+FEE)-(1-FEE)
    log_ratio = np.log1p(a)+np.log((1+FEE)/(1-FEE))
    metric = dict(price=a, hold_net=cost, log=log_ratio, upside=(a >= .1).astype(float),
                  downside=(a <= -.1).astype(float), avoid_good=(cost < 0).astype(float),
                  saved=np.maximum(-cost, 0), missed=np.maximum(cost, 0),
                  clip=np.clip(cost, -.3, .3))
    n = len(a)
    N = np.bincount(day)
    avg = {k: np.bincount(day, weights=v)[day]/N[day] for k,v in metric.items()}
    rows = []
    for name, mask in tests.items():
        g = np.asarray(mask)[ok]
        m = g.sum()
        if not m:
            continue
        r = dict(period=period, horizon=horizon, gate=name, events=n, skip=m, rate=m/n,
                 dates=np.unique(day[g]).size, mid=np.median(a[g]))
        for key, vec in metric.items():
            r[key] = vec[g].mean()
            r[f"{key}_same"] = avg[key][g].mean()
            r[f"{key}_edge"] = r[key]-r[f"{key}_same"]
        for key in ("saved", "missed", "upside", "downside"):
            vec = metric[key]
            if vec.sum() > 0:
                r[f"{key}_share"] = vec[g].sum()/vec.sum()
                r[f"{key}_share_same"] = avg[key][g].sum()/vec.sum()
        rows.append(r)
    return rows


def bootstrap(day, value, lo, hi):
    """60-session circular block diagnostic, not a multiple-testing correction."""
    rng = np.random.default_rng(47930)
    width = 60
    n = hi-lo
    sums = np.bincount(day-lo, weights=value, minlength=n)
    counts = np.bincount(day-lo, minlength=n)
    samples = []
    for _ in range(40):
        starts = rng.integers(0, n, (100, (n+width-1)//width, 1))
        idx = (starts+np.arange(width)).reshape(100, -1)[:, :n] % n
        denom = counts[idx].sum(1)
        samples.extend(sums[idx].sum(1)[denom > 0]/denom[denom > 0])
    return np.quantile(samples, [.025, .975])


def audit(q, z, first, stop):
    """Tail concentration, calendar weighting, and unresolved sales marked separately."""
    z = z.copy()
    z["net"] = -z.gain
    z["edge"] = z.net-z.groupby("signal").net.transform("mean")
    pending = z.back.isna()
    s = z.s[pending].to_numpy()
    e = np.full(len(s), stop-1)
    stale = (q.bars["flag"][s, e] & VALID) == 0
    while stale.any():
        e[stale] -= 1
        assert (e >= z.sold[pending]).all()
        stale = (q.bars["flag"][s, e] & VALID) == 0
    z.loc[pending, "open_mark"] = q.bars["cl"][s, e]/z.exit_price[pending].to_numpy()-1
    # For unresolved cases, compare proceeds if remaining shares were sold at the mark.
    # Both sides pay the sale fee once, and no unobserved buy is assumed.
    z["marked"] = z.net.fillna(z.open_mark*(1-FEE))
    records = []
    for name in ("quiet_high", "quiet_break"):
        g = z[z[name] & ~pending]
        u = z[z[name] & pending]
        day = g.signal.to_numpy()
        lo, hi = bootstrap(day, g.net.to_numpy(), first, stop)
        low, high = bootstrap(day, g.edge.to_numpy(), first, stop)
        records.append(dict(
            gate=name, closed=len(g), names=g.s.nunique(), dates=g.signal.nunique(),
            delayed=int((g.sold > g.signal+1).sum()), days_equal=g.groupby("signal").net.mean().mean(),
            skip_big_up=int((g.cash >= .1).sum()), skip_big_down=int((g.cash <= -.1).sum()),
            wins=int((g.net > 0).sum()), no_best=g.net.nsmallest(len(g)-1).mean(),
            top5_missed=g.net.nlargest(5).sum()/g.net.clip(lower=0).sum(),
            net_lo=lo, net_hi=hi, edge_lo=low, edge_hi=high, pending=len(u),
            open_price=u.open_mark.mean(), all_marked=z.marked[z[name]].mean()))
    return pd.DataFrame(records)


def main(phase):
    q = Study()
    lo, hi = q.span("test")
    cutoff = int(np.searchsorted(q.days, "2024-01-01"))
    first, stop = (lo, cutoff) if phase == "train" else (cutoff, hi)
    x = read_ledger(first, stop)
    z = inputs(q, x, stop)
    tests = groups(z)
    if phase == "review":
        tests = {k: tests[k] for k in ("all", "quiet_high", "quiet_break", "limit",
                 "limit_repeat", "loud_stall", "loud_thrust", "new_high_strong", "tight_after_limit")}
    assert not (tests["quiet_break"] & ~tests["quiet_high"]).any()
    obs = labels(q, x, stop)
    rows = []
    year = q.years[x.signal.to_numpy()]
    for h, y in obs.items():
        rows.extend(compare(y, x.signal.to_numpy(), tests, h, phase))
        for yr in np.unique(year):
            rows.extend(compare(np.where(year == yr, y, np.nan), x.signal.to_numpy(), tests, h, int(yr)))
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"{phase}.csv", index=False, encoding="utf-8-sig")
    z = x.join(z)
    z["date"] = q.days[z.signal]
    z["symbol"] = q.stocks.symbol.to_numpy()[z.s]
    for key in ("quiet_high", "quiet_break"):
        z[key] = tests[key]
    for h, y in obs.items():
        z[h] = y
    audit(q, z, first, stop).to_csv(OUT / f"{phase}_audit.csv", index=False, encoding="utf-8-sig")
    z.to_parquet(OUT / f"{phase}_events.parquet", index=False)
    print(phase, q.days[first], q.days[stop-1], len(x), "delayed", sum(x.sold > x.signal+1),
          "unresolved", x.back.isna().sum(), "invalid V", (~np.isfinite(z.vol)).sum(), flush=True)
    cash = df[(df.period == phase) & (df.horizon == "cash")].set_index("gate")
    for h in ("d20", "d60"):
        b = df[(df.period == phase) & (df.horizon == h)].set_index("gate")
        cash[h] = b.price
        cash[h+"_edge"] = b.price_edge
    print(cash[["skip","rate","price","hold_net","log","log_edge","clip_edge","upside","downside",
                "saved_share","missed_share","d20","d20_edge","d60","d60_edge"]].round(4).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["train", "review"])
    args = parser.parse_args()
    with study_command(OUT):
        main(args.phase)
