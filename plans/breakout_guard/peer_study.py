"""Monthly peers for the breakout study. The command only analyses the development period."""
from __future__ import annotations

import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
            "ARROW_NUM_THREADS"):
    os.environ[key] = "1"
from guard_data import Market, OUT, FEE, RESET, SELL, reference, study_command, np, pd
from guard_ops import make, defer, paired_stats
import pyarrow as pa
import pyarrow.parquet as pq

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
DEST = OUT / "peers"
LOOKBACK = 126
K = 8
WIDTH = 96


def monthly_peers(m, cut, ids):
    """Match only requested targets against the entire historical panel at month open cut."""
    ids = np.asarray(ids, dtype=int)
    peers = np.full((len(ids), K), -1, dtype=np.int32)
    quality = np.full(peers.shape, np.nan)
    start = cut - LOOKBACK - 1
    if start < 0:
        return peers, quality
    window = slice(start, cut)
    c = m.c[window]
    good = m.valid(window, slice(None)) & (c > 0)
    ok = good[1:] & good[:-1]
    use = (ok.sum(0) >= 110) & ok[-1] & (m.bar[start] == m.bar[cut-1])
    pool = np.flatnonzero(use)
    ok = ok[:, pool]
    log_c = np.log(np.where(good[:, pool], c[:, pool], 1.))
    market = np.diff(np.log(m.index[window]))
    residual = np.diff(log_c, axis=0) - market[:, None]
    mean = np.where(ok, residual, 0.).sum(0)/ok.sum(0)
    x = np.where(ok, residual - mean, 0.).T
    norm = np.sqrt((x*x).sum(1))
    pool = pool[norm > 1.e-12]
    x = np.ascontiguousarray(x[norm > 1.e-12]/norm[norm > 1.e-12, None])
    if len(pool) <= K:
        return peers, quality
    pos = np.full(c.shape[1], -1, int)
    pos[pool] = np.arange(len(pool))
    rows = np.flatnonzero(pos[ids] >= 0)
    for i in range(0, len(rows), WIDTH):
        dest = rows[i:i+WIDTH]
        target = pos[ids[dest]]
        sim = x[target] @ x.T
        sim[np.arange(len(target)), target] = -np.inf
        # Keep every tie through the cutoff, then break ties by panel id.
        threshold = np.partition(sim, -K, axis=1)[:, -K]
        for j, row in enumerate(dest):
            hits = np.flatnonzero(sim[j] >= max(.30, threshold[j]))
            rank = hits[np.lexsort((pool[hits], -sim[j, hits]))[:K]]
            n = len(rank)
            peers[row, :n] = pool[rank]
            quality[row, :n] = sim[j, rank]
    assert not (peers == ids[:, None]).any()
    return peers, quality


def peer_features(m, t, s):
    """As-of close inputs only. No dependency on the sale price, outcomes or another alert."""
    t, s = np.asarray(t, int), np.asarray(s, int)
    assert len(t) == len(s) and (t >= 20).all()
    months = np.asarray(m.days, dtype="datetime64[M]")
    cuts = np.searchsorted(months, months[t])
    out = {"t": t, "s": s, "cut": cuts}
    links = np.full((len(s), K), -1, dtype=np.int32)
    quality = np.full(links.shape, np.nan)
    for cut in np.unique(cuts):
        ix = np.flatnonzero(cuts == cut)
        ids, inverse = np.unique(s[ix], return_inverse=True)
        p, q = monthly_peers(m, cut, ids)
        links[ix], quality[ix] = p[inverse], q[inverse]
    for j in range(K):
        out[f"peer{j}"] = links[:, j]
        out[f"sim{j}"] = quality[:, j]
    out["links"] = (links >= 0).sum(1)
    for h in (1, 5, 20):
        out[f"n{h}"] = np.zeros(len(s), dtype=int)
        for col in ("med", "beat"):
            out[f"{col}{h}"] = np.full(len(s), np.nan)
    for i in range(0, len(t), 1024):
        sl = slice(i, i+1024)
        day = t[sl, None]
        peer = np.maximum(0, links[sl])
        c = m.c[day, peer]
        # Exclude broken histories both over the return window and since group formation.
        ok = (links[sl] >= 0) & (m.bar[day, peer] == m.bar[cuts[sl, None]-1, peer])
        for h in range(21):
            start = day-h
            ok &= m.valid(start, peer) & (m.c[start, peer] > 0)
            if h not in (1, 5, 20):
                continue
            valid = ok & (m.bar[day, peer] == m.bar[start, peer])
            x = c/np.where(valid, m.c[start, peer], 1.) * m.index[start]/m.index[day] - 1.
            n = valid.sum(1)
            out[f"n{h}"][sl] = n
            z = np.sort(np.where(valid, x, np.inf), axis=1)
            r = np.arange(len(n))
            median = (z[r, np.maximum(0, (n-1)//2)] + z[r, n//2]) * .5
            out[f"med{h}"][sl] = np.where(n >= 5, median, np.nan)
            frac = (valid & (x > 0)).sum(1) / np.maximum(n, 1)
            out[f"beat{h}"][sl] = np.where(n >= 5, frac, np.nan)
    return pd.DataFrame(out)


def peer_rules(f, p):
    """Each pair is (condition, parent pool) for same-date random expectation."""
    assert np.array_equal(f.t, p.t) and np.array_equal(f.s, p.s)
    rise, new, lock = f.r5 > .05, f.new60, f.lock
    mild = (f.r5 <= .10+1.e-10) & ~f.recentlock
    strong = (p.med5 >= .04) & (p.beat5 >= .70)
    medium = (p.med20 >= .08) & (p.beat20 >= .70)
    today = (p.med1 >= .02) & (p.beat1 >= .70)
    weak = p.med5 <= 0
    fresh = today & (p.med5 < .04)
    lag = (f.x5 >= -.04) & (f.x5 <= .01)
    lead = (f.x5 >= .03)
    all_rows = p.s >= 0
    return {
        "all": (all_rows, all_rows),
        "rise": (rise, all_rows),
        "rise_strong": (rise & strong, rise),
        "rise_weak": (rise & weak, rise),
        "rise_medium": (rise & medium, rise),
        "rise_today": (rise & today, rise),
        "rise_fresh": (rise & fresh, rise),
        "rise_both": (rise & strong & medium, rise),
        "new_strong": (new & strong, new),
        "new_weak": (new & weak, new),
        "new_today": (new & today, new),
        "mild_strong": (mild & strong, mild),
        "mild_medium": (mild & medium, mild),
        "mild_today": (mild & today, mild),
        "mild_new_strong": (mild & new & strong, mild & new),
        "strong_lag": (lag & strong, lag),
        "strong_lead": (lead & strong, lead),
        "hot_group": (rise & (p.med5 >= .08) & (p.beat5 >= .70), rise),
        "lock_strong": (lock & strong, lock),
        "lock_weak": (lock & weak, lock),
        "lock_today": (lock & today, lock),
        "first_strong": (f.firstlock & strong, f.firstlock),
    }


def lag_rules(f, p):
    """Exploratory follow-ups to the very small original lag group."""
    assert np.array_equal(f.t, p.t) and np.array_equal(f.s, p.s)
    all_rows = p.s >= 0
    lag5 = f.x5 <= .02
    rise5 = f.r5 > .05
    old = (f.x5 >= -.04) & (f.x5 <= .01)
    z = {
        "relative_slow": (lag5, all_rows),
        "relative_band": (old, all_rows),
        "relative_band_supported": (old & (p.med5 > 0), old),
        "relative_band_weak": (old & (p.med5 <= 0), old),
    }
    for h in (1, 5, 20):
        below = f[f"x{h}"] < p[f"med{h}"]
        supports = p[f"med{h}"] > 0
        z[f"lag{h}"] = (below, all_rows)
        z[f"lag{h}_supports"] = (below & supports, all_rows)
        z[f"lag{h}_slow"] = (below & lag5, lag5)
        z[f"lag{h}_slow_supports"] = (below & lag5 & supports, lag5)
        z[f"lag{h}_rise"] = (below & rise5, rise5)
        z[f"lag{h}_rise_supports"] = (below & rise5 & supports, rise5)
    return z


def read_dev(name):
    return pq.read_table(OUT/f"dev_{name}.parquet", use_threads=False).to_pandas(use_threads=False)


def develop():
    m = Market()
    b = reference(m, "dev")
    d = b.tape
    pd.testing.assert_frame_equal(d, read_dev("base"))
    f = read_dev("features")
    assert (d.sold < b.hi).all() and (d.back <= b.hi).all() and d.year.max() == 2023
    assert np.array_equal(f.t, d.signal) and np.array_equal(f.s, d.s)
    p = peer_features(m, f.t, f.s)
    DEST.mkdir(exist_ok=True, parents=True)
    p.to_parquet(DEST/"dev_peers.parquet", index=False)
    eligible = ~d.initial
    print("peer support", len(d), int(eligible.sum()), int((eligible & p.med5.notna()).sum()), flush=True)
    return m, b, f, p


def mean(v):
    return float(np.mean(v)) if len(v) else np.nan


def day_average(t, v, pool):
    n = np.bincount(t[pool], minlength=t.max()+1)
    total = np.bincount(t[pool], weights=v[pool], minlength=len(n))
    return total/np.maximum(1, n)


def marks(y, use):
    """Fixed horizon starts at the actual open sale, including any execution delay."""
    out = {}
    for h in (20, 60):
        r = y[f"f{h}"].to_numpy()
        run = y[f"run{h}"].to_numpy()
        fail = y[f"fail{h}"].to_numpy()
        z = use & np.isfinite(r)
        k = use & np.isfinite(run)
        out.update({f"n{h}": int(z.sum()), f"up{h}": int((r[z] > 1.e-10).sum()),
                    f"positive{h}": mean(r[z] > 1.e-10), f"return{h}": mean(r[z]),
                    f"n_path{h}": int(k.sum()), f"run{h}": mean(run[k]),
                    f"fail{h}": mean(fail[k])})
    return out


def compare(m, b, f, p, y):
    """Per-exit comparisons only. The exploratory rules follow inspection of primary results."""
    d = b.tape
    assert len(y) == len(d)
    t = d.signal.to_numpy()
    yr = d.year.to_numpy()
    quarter = np.asarray(m.days, dtype="datetime64[M]")[t].astype(int)//3
    executed = ~d.initial.to_numpy()
    closed = executed & d.closed.to_numpy()
    base = make(m, b, "base")
    bin_id = (t-t.min())*6 + np.digitize(f.x5, [0., .02, .05, .10, .15], right=True)
    initial = peer_rules(f, p)
    groups = {tag: (sel.to_numpy() & executed, parent.to_numpy() & executed)
              for tag, (sel, parent) in {**initial, **lag_rules(f, p)}.items()}
    outcomes, policies, years, quarters = [], [], [], []
    for tag, (sel, parent) in groups.items():
        assert not (sel & ~parent).any()
        outcomes.append(dict(group=tag, signals=int(sel.sum()), dates=len(np.unique(t[sel])),
                             names=len(np.unique(d.s.to_numpy()[sel])), closed=int((sel & closed).sum()),
                             censored=int((sel & ~closed).sum()), **marks(y, sel)))
    for action, h in (("skip", 1), ("fixed", 1), ("fixed", 5), ("red", 5)):
        order = defer(m, b, action, h)
        label = action if action == "skip" else f"{action}{h}"
        alt = make(m, b, label, order)
        value = alt.delta
        rand = day_average(t, value, closed)
        for tag, (sel, parent) in groups.items():
            hit = closed & sel
            n = hit.sum()
            pl = make(m, b, label, order, mask=sel)
            stats = paired_stats(d, base, pl)
            np.testing.assert_allclose(pl.delta, np.where(sel, value, 0.))
            assert stats["chosen"] == n
            day = day_average(t, value, hit)
            matched = day_average(t, value, closed & parent)
            bins = day_average(bin_id, value, closed & parent)
            competitors = np.bincount(bin_id[closed & parent & ~sel], minlength=bin_id.max()+1)
            active = np.unique(t[hit])
            dates = t[hit]
            delta = value[hit]
            excess = delta - matched[dates]
            annual, residual = [], []
            for year in np.unique(yr):
                use = yr[hit] == year
                annual.append(delta[use].sum())
                residual.append(excess[use].sum())
                years.append(dict(group=tag, action=label, year=year, n=int(use.sum()),
                                  log_sum=annual[-1], log_mean=mean(delta[use]), excess_sum=residual[-1],
                                  excess_mean=mean(excess[use]), **marks(y, sel & (yr == year))))
            # Cluster-level standard error of excess over the within-parent date match.
            # Signals with overlapping windows can still be correlated across quarters.
            noise = []
            for q in np.unique(quarter[hit]):
                use = quarter[hit] == q
                noise.append(excess[use].sum() - len(excess[use])*mean(excess))
                quarters.append(dict(group=tag, action=label, quarter=str(q//4+1970)+"Q"+str(q%4+1),
                                     n=int(use.sum()), log_sum=delta[use].sum(), excess_sum=excess[use].sum()))
            k = len(noise)
            se = np.sqrt(np.dot(noise, noise)*k/(k-1))/n if k > 1 else np.nan
            policies.append(dict(group=tag, action=label, phase="main" if tag in initial else "extra", **stats,
                                 over_bin=mean(delta-bins[bin_id[hit]]),
                                 competitors=int((competitors[bin_id[hit]] > 0).sum()),
                                 days=len(active), by_day=mean(day[active]), same_day=mean(rand[dates]),
                                 over_day=mean(delta-rand[dates]), same_parent=mean(matched[dates]),
                                 over_parent=mean(excess), over_parent_se=se, quarters=k,
                                 after_best=sum(annual)-max(annual),
                                 matched_after_best=sum(residual)-max(residual),
                                 years_up=int((np.array(annual)>0).sum()),
                                 marked=mean(value[sel]),
                                 gate=(n >= 300 and stats["protection"] >= .95 and stats["keep10"] >= .95
                                       and stats["pain_reduction"] > 0 and delta.sum() > 0
                                       and sum(annual)-max(annual) > 0 and excess.sum() > 1.e-10)))
    return [pd.DataFrame(x) for x in (outcomes, policies, years, quarters)]


def audit_asof(m, f, p):
    """Replay one close in each development year with inputs truncated to that close."""
    from types import SimpleNamespace
    for year in range(2019, 2024):
        ids = np.flatnonzero(m.years[f.t.to_numpy()] == year)
        j = ids[len(ids)//2]
        day = int(f.t.iloc[j])
        z = slice(None, day+1)
        past = SimpleNamespace(days=m.days[z], index=m.index[z], c=m.c[z], bar=m.bar[z], flag=m.flag[z])
        past.valid = lambda a, b: Market.valid(past, a, b)
        actual = peer_features(past, [day], [f.s.iloc[j]])
        pd.testing.assert_frame_equal(actual, p.iloc[[j]].reset_index(drop=True), rtol=1.e-10, atol=1.e-12)
    # Recompute the peer medians and breadth on a spread of dates, including uncovered rows.
    for row in p.iloc[::113].itertuples(index=False):
        peers = [getattr(row, f"peer{k}") for k in range(K) if getattr(row, f"peer{k}") >= 0]
        assert len(peers) == len(set(peers)) and row.s not in peers
        for h in (1, 5, 20):
            gains = []
            for s in peers:
                a = row.t-h
                if m.bar[min(a, row.cut-1), s] == m.bar[row.t, s] and m.valid(slice(a, row.t+1), s).all():
                    gains.append((m.c[row.t, s]/m.c[a, s]) / (m.index[row.t]/m.index[a]) - 1.)
            assert len(gains) == getattr(row, f"n{h}")
            if len(gains) < 5:
                assert np.isnan(getattr(row, f"med{h}")) and np.isnan(getattr(row, f"beat{h}"))
            else:
                np.testing.assert_allclose(np.median(gains), getattr(row, f"med{h}"), atol=1.e-12)
                np.testing.assert_allclose(mean(np.array(gains) > 0), getattr(row, f"beat{h}"))


def lag_exit(m, f, p=None):
    """Exploratory gate, for use with guard_ops.defer(m, b, 'red', 5)."""
    if p is None:
        p = peer_features(m, f.t, f.s)
    assert np.array_equal(f.t, p.t) and np.array_equal(f.s, p.s)
    return ((f.x5 <= .02) & (p.med5 > 0) & (f.x5 < p.med5)).to_numpy()


def audit_lag(m, b, f, p):
    """Test execution one sale at a time, then quantify selected-group risk and outliers."""
    d = b.tape
    sel = lag_exit(m, f, p)
    np.testing.assert_array_equal(sel, lag_rules(f, p)["lag5_slow_supports"][0])
    sel &= ~d.initial.to_numpy()
    assert not b.strict and b.delay == 0
    order = defer(m, b, "red", 5)
    for row in d[sel].itertuples():
        start = row.signal
        sale = row.back
        queue = False
        for day in range(start+1, min(start+19, b.hi-1)):
            if m.rank(day, row.s) > RESET:
                break
            if day == start+5 or (m.valid(day, row.s) and m.c[day, row.s] < m.c[day-1, row.s]):
                queue = True
            if queue and m.flag[day+1, row.s] & SELL:
                sale = day+1
                break
        assert sale == order[row.Index]
    rows = []
    for fee in (FEE, .003):
        base = make(m, b, "base", fee=fee)
        plan = make(m, b, "lag", order, mask=sel, fee=fee)
        for name, group in (("all", sel), ("positive5", sel & (f.r5 > 0)), ("rise5", sel & (f.r5 > .05)),
                            ("new60", sel & f.new60), ("nonpositive5", sel & (f.r5 <= 0))):
            active = np.asarray(group) & d.closed.to_numpy()
            z = np.sort(plan.delta[active])
            if not len(z):
                continue
            stats = paired_stats(d, base, plan, active)
            rows.append(dict(group=name, fee=fee, **stats, median=np.median(z),
                             after_top_1=mean(z[:-1]), after_top_10=mean(z[:-10])))
    return pd.DataFrame(rows)


def report(m, b, f, p):
    y = read_dev("outcomes")
    audit_asof(m, f, p)
    risk = audit_lag(m, b, f, p)
    risk.to_csv(DEST/"lag_risk.csv", index=False, encoding="utf-8-sig")
    results = compare(m, b, f, p, y)
    for title, frame in zip(("outcomes", "policies", "years", "quarters"), results):
        frame.to_csv(DEST/f"{title}.csv", index=False, encoding="utf-8-sig")
    cols = ["group", "action", "chosen", "chosen_log", "by_day", "over_day", "over_parent",
            "protection", "keep10", "pain_reduction", "years_up", "after_best", "gate"]
    stats = results[1]
    print(results[0][results[0].group.isin(["rise_strong","rise_weak","hot_group","strong_lag"])].round(4).to_string(index=False))
    print(stats[stats.gate][cols].round(5).to_string(index=False))


if __name__ == "__main__":
    with study_command(DEST):
        report(*develop())
