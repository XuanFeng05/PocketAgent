"""Conditional exit attribution, matched duration and loss tails. Read DURATION.md."""
from evaluate import Ledger, LOOKUP, OUT, H, np, pd, drawdown, PATHS, SLICES
from linked import curve_details
from extra import Extra
from symmetry import Symmetry
from rules import Rule
from sell import simulate


def left_tail(values, weights, mass=.05):
    """Weighted average in the lowest mass, sharing a fractional boundary exactly."""
    assert 0 < mass <= 1 and len(values) == len(weights)
    assert (weights >= 0).all() and np.isclose(weights.sum(), 1.)
    ix = np.argsort(values)
    edges = np.minimum(mass, np.cumsum(weights[ix]))
    return float(np.dot(values[ix], np.diff(edges, prepend=0.)) / mass)


def mature(cal, event, lookback):
    at = cal.loc[event]
    eligible = cal.loc[(cal.t+H <= at.t) & (cal.mark <= at.date), "event"].to_numpy()
    assert len(eligible) >= 12 and (eligible < event).all()
    return eligible[-lookback:] if lookback else eligible


def schedules(days, sets):
    """Round only after giving each historical event equal influence."""
    return np.array([min(H, max(2, int(np.floor(.5 + days[idx].mean())))) for idx in sets])


def historical_bands(s, details):
    """Pointwise intervals for the recorded paired gaps, keeping actual histories intact."""
    rows = []
    for (mode, k, w), a in details.groupby(["order","rule","lookback"]):
        years = a.date.str[:4].astype(int)
        labels = np.arange(years.min(), years.max()+1)
        counts = years.value_counts().reindex(labels, fill_value=0).to_numpy()
        changes = a.groupby(years)[["delta","dd_delta"]].sum().reindex(labels, fill_value=0)
        rng = np.random.default_rng(59287)
        starts = rng.integers(len(labels),size=(30000,(len(labels)+1)//2))
        y = np.stack((starts,(starts+1)%len(labels)),axis=-1).reshape(len(starts),-1)[:,:len(labels)]
        denom = counts[y].sum(axis=1)
        chosen = changes.to_numpy()[y].sum(axis=1)
        diff = chosen[denom>0]/denom[denom>0,None]
        low, high = np.quantile(diff,[.025,.975],axis=0)
        rows.append(dict(order=mode,rule=k,lookback=w,period="full",lo=low[0],hi=high[0],
            dd_lo=low[1],dd_hi=high[1]))
    return pd.DataFrame(rows)


def by_day(s):
    items, grid, payoffs = [], [], []
    for day in range(2, H + 1):
        result = simulate(Rule("d"+str(day), "时间", str(day), day=day), s.t)
        payout = s.mean(result.path)
        grid.append(payout.T)
        payoffs.append(result.path[-1])
        items.append(pd.DataFrame(dict(day=day, event=s.events.event, date=s.events.date,
            ret=payout[-1], dd=drawdown(1+payout), days=s.mean(result.day, s.active),
            win=s.mean(result.path[-1]>1.e-8, s.active), residual=s.add(result.residual))))
    pd.concat(items).to_csv(OUT/"fixed_windows.csv", index=False)
    series = np.stack(grid)
    avg_days = np.stack([f.days.to_numpy() for f in items])
    np.testing.assert_allclose(series[-1], s.mean(s.reference.path).T)
    return series, avg_days, np.stack(payoffs)


def components(s, actual, fixed, payoffs):
    """Post-hoc arithmetic only. Permuting sale dates is not an executable benchmark."""
    share = np.stack([s.mean(actual.day == d, s.active) for d in range(2, H + 1)])
    np.testing.assert_allclose(share.sum(axis=0), 1.)
    shuffled = (share * fixed[:, :, -1]).sum(axis=0)
    per_name = payoffs[np.maximum(0, actual.day - 2), np.arange(len(s.e))]
    at_close = s.mean(per_name)
    base, realized = fixed[-1, :, -1], s.mean(actual.path[-1])
    parts = np.stack([shuffled - base, at_close - shuffled, realized - at_close])
    np.testing.assert_allclose(parts.sum(axis=0), realized - base, atol=1.e-10)
    return parts


def main():
    s = Ledger()
    x, y = Extra(s), Symmetry(s)
    ids = s.events.loc[s.events.is_full,"event"].to_numpy()
    assert len(ids) == 44
    priors = {w: [mature(s.events, idx, w) for idx in ids] for w in (0, 12)}
    series, age, payoffs = by_day(s)
    calendar = s.t["dates"]
    matched, details, tails = [], [], []
    slices = {period: s.events["is_"+period].to_numpy() for period in SLICES}
    for mode in PATHS:
        for k in [*LOOKUP, *x.mapping, *y.defs]:
            z = y.make(k,mode=mode) if k in y.defs else x.make(k,mode)
            days = s.mean(z.day, s.active)
            pnl = s.mean(z.path).T
            actual = pnl[ids]
            risk = drawdown(1+actual,axis=1)
            parts = components(s, z, series, payoffs)
            for period, events in slices.items():
                keep = events[s.e] & s.active
                w = 1 / s.events.active.to_numpy()[s.e[keep]] / events.sum()
                net = z.path[-1,keep]
                when, who, price = parts[:,events].mean(axis=1)
                tails.append(dict(order=mode, rule=k, period=period, n=len(net),
                     ret=pnl[events,-1].mean(), when=when, who=who, price=price,
                     es05=left_tail(net,w), loss15=w[net<=-.15].sum(), loss20=w[net<=-.20].sum(),
                     profit20=w[net>=.20].sum(), worst=net.min(), avg_days=days[events].mean()))
            for w, history in priors.items():
                planned = schedules(days, history)
                ctrl = series[planned-2,ids]
                alt_risk = drawdown(1+ctrl, axis=1)
                ctrl_days = age[planned-2,ids]
                real = actual[:,-1]
                control = ctrl[:,-1]
                if k in ("tp5","tp10","tp15","tp20","sl10","userATR","box15_10","hold20","trailstop10_8"):
                    for j, event in enumerate(ids):
                        details.append(dict(order=mode, rule=k, lookback=w, event=event,
                             date=s.events.date.iat[event], last_seen=s.events.mark.iat[history[j][-1]],
                             prior=len(history[j]), planned=planned[j], ctrl_days=ctrl_days[j],
                             days=days[event], ret=real[j], ctrl=control[j], delta=real[j]-control[j],
                             dd=risk[j], ctrl_dd=alt_risk[j], dd_delta=risk[j]-alt_risk[j]))
                for period in ["full","early","middle","late","recent"]:
                    a = slices[period][ids]
                    idx = ids[a]
                    assert len(idx) == slices[period].sum()
                    start = s.events.date.iat[idx[0]]
                    links = [curve_details(value[a].T,calendar[idx],start)[0]["drawdown"] for value in (actual,ctrl)]
                    gap = real[a]-control[a]
                    matched.append(dict(order=mode, rule=k, period=period, lookback=w,
                        n=len(idx), days=days[idx].mean(), ctrl_days=ctrl_days[a].mean(),
                        ret=real[a].mean(), ctrl=control[a].mean(), delta=gap.mean(),
                        dd=risk[a].mean(), ctrl_dd=alt_risk[a].mean(),
                        maxdd=risk[a].max(), ctrl_max=alt_risk[a].max(),
                        linked=links[0], ctrl_link=links[1], better=(gap>1e-8).sum(),
                        safer=(risk[a]<alt_risk[a]-1e-8).sum(),
                        both=((gap>1e-8)&(risk[a]<alt_risk[a]-1e-8)).sum(),
                        omitbest=(gap.sum()-gap.max())/(len(idx)-1)))
        print(mode, len(matched), flush=True)
    d = pd.DataFrame(matched).merge(historical_bands(s,pd.DataFrame(details)),
        on=["order","rule","lookback","period"], how="left", validate="one_to_one")
    d.to_csv(OUT/"duration.csv",index=False)
    pd.DataFrame(details).to_csv(OUT/"duration_windows.csv",index=False)
    pd.DataFrame(tails).to_csv(OUT/"exit_parts.csv",index=False)
    focus = d.query("period=='full' and order=='low_first' and lookback==0").set_index("rule")
    print(focus.loc[["hold20","tp5","tp10","tp15","tp20","sl10","box15_10","userATR"],
          "days ctrl_days ret ctrl delta dd ctrl_dd linked ctrl_link better".split()].round(4).to_string())


if __name__=="__main__":main()
