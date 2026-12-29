"""Synthetic order-clock tests. No Study, historical files, or report writers."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest


@pytest.fixture(scope="module")
def rules():
    # Other studies also import a module called discovery. Keep the script-style
    # imports local to this fixture and restore the runner's search path.
    here = Path(__file__).resolve().parent
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(sys, "path", [str(here), *sys.path])
        # guard_data sets these at import time. Restore the outer test environment.
        for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            patch.setenv(key, "1")
        previous = sys.modules.pop("discovery", None)
        try:
            import policies
            from pair_data import STRICT_BC, STRICT_SC

            flags = (policies.VALID | policies.BUY | policies.SELL | policies.BUY_C |
                     policies.SELL_C | policies.STRICT_BUY | policies.STRICT_SELL |
                     STRICT_BC | STRICT_SC)
            yield SimpleNamespace(api=policies, flags=flags, strict_sc=STRICT_SC)
        finally:
            sys.modules.pop("discovery", None)
            if previous is not None:
                sys.modules["discovery"] = previous


class SyntheticMarket:
    c0 = e0 = 0

    def __init__(self, rules, scores):
        self.api = rules.api
        self.new = np.asarray(scores, dtype="f4")
        if self.new.ndim == 1:
            self.new = self.new[:, None]
        n = len(self.new)
        self.o = np.full(self.new.shape, 10.)
        self.c = self.o.copy()
        self.flag = np.full(self.new.shape, rules.flags, dtype=int)
        self.bar = np.zeros_like(self.flag)
        self.years = np.full(n, 2019)
        self.days = pd.bdate_range("2019-01-01", periods=n).strftime("%Y-%m-%d").to_numpy()
        self.index = np.ones(n)
        self.cal = pd.DataFrame({"below": np.zeros(n), "inc": np.zeros(n)})
        self.p = {"bias": np.zeros(self.new.shape)}

    def jan(self, year):
        return int(self.years.searchsorted(year))

    def rank(self, t, s):
        return self.new[t, s]

    def valid(self, t, s):
        return (self.flag[t, s] & self.api.VALID) != 0

    def atr(self, t, s):
        return .03 * self.c[t, s]

    def book(self, **kwargs):
        return self.api.reference(self, (2019, 2019), **kwargs)


def fills(api, book, plan):
    (buys, i), (sales, j, close) = api.orders(book, plan)
    rows = [(int(t), int(s), "buy") for t, s in zip(buys, book.s[i])]
    rows.extend((int(t), int(s), "close" if c else "open")
                for t, s, c in zip(sales, book.s[j], close))
    return sorted(rows)


def auction(m, book):
    due, allowed = m.api.closing_orders(m, book)
    return m.api.make(m, book, "auction", due, close=allowed, action="close")


@pytest.mark.parametrize("blocked", [False, True])
def test_failed_close_cancels_before_buy_permission_is_known(rules, blocked):
    m = SyntheticMarket(rules, [.6, .1, .6, .7, .7, .7])
    m.flag[2, 0] &= ~m.api.SELL_C
    if blocked:
        m.flag[3, 0] &= ~m.api.BUY  # Selling remains possible at this open.
    book = m.book()
    assert book.tape.sold.tolist() == [2]
    assert book.tape.back.tolist() == [4 if blocked else 3]
    # The recovery at close 2 withdraws the pending sale in both worlds.
    assert fills(m.api, book, auction(m, book)) == [(1, 0, "buy")]


@pytest.mark.parametrize("close_blocked", [False, True])
def test_blocked_open_waits_for_first_executable_open(rules, close_blocked):
    m = SyntheticMarket(rules, [.6, .1, .3, .5, .4, .6, .7])
    m.flag[2, 0] &= ~m.api.SELL  # Close 2 alone cannot activate the auction.
    if close_blocked:
        m.flag[3, 0] &= ~m.api.SELL_C
        m.flag[4, 0] &= ~m.api.SELL
    book = m.book()
    assert book.tape.sold.tolist() == [3]
    expected = (5, 0, "open") if close_blocked else (3, 0, "close")
    assert fills(m.api, book, auction(m, book)) == [(1, 0, "buy"), expected, (6, 0, "buy")]


@pytest.mark.parametrize("last_blocked", [False, True])
def test_failed_close_expires_after_nineteenth_open(rules, last_blocked):
    m = SyntheticMarket(rules, [.6, .1] + [.3] * 20 + [.6, .6])
    m.flag[2, 0] &= ~m.api.SELL_C
    m.flag[3:20 + int(last_blocked), 0] &= ~m.api.SELL
    book = m.book()
    expected = [(1, 0, "buy")]
    if not last_blocked:
        expected += [(20, 0, "open"), (23, 0, "buy")]
    assert fills(m.api, book, auction(m, book)) == expected


def test_initial_deferral_and_blocked_recovery_require_fresh_score(rules):
    m = SyntheticMarket(rules, [.1, .6, .5, np.nan, .6, .6])
    m.flag[2, 0] &= ~m.api.BUY
    book = m.book()
    assert book.tape.initial.tolist() == [True]
    # Not a sale. The blocked purchase cannot be retried at 50% or on a missing score.
    skip = m.api.make(m, book, "skip", book.tape.back.to_numpy())
    for plan in (auction(m, book), skip):
        assert not plan.chosen.any()
        assert fills(m.api, book, plan) == [(5, 0, "buy")]


def test_protection_is_capped_per_closed_sale(rules):
    tape = pd.DataFrame({"closed": [True] * 4 + [False, True],
                         "initial": [False] * 5 + [True]})
    base = SimpleNamespace(log=np.array([.1, -.2, .2, -.1, 1., 1.]),
                           change=np.array([-.1, .2, -.2, .1, -.3, -.3]))
    alt = SimpleNamespace(log=np.array([.2, -.1, .1, -.15, 0., 0.]),
                          change=np.array([-.2, .1, -.1, .15, 0., 0.]),
                          chosen=np.ones(6, bool), out=np.zeros(6), back=np.ones(6))
    result = rules.api.paired_stats(tape, base, alt)
    assert result["n"] == 4
    assert result["protection"] == pytest.approx(2 / 3)
    assert result["total_protection"] == pytest.approx(1.)
    assert result["pain_reduction"] == pytest.approx(1 / 6)
    assert result["keep10"] == 1. and result["keep20"] == 0.


def synthetic_prefix(rules, end):
    """Generate the same path for every cutoff, then expose only the prefix."""
    rng = np.random.default_rng(123)
    shape = (125, 13)
    values = rng.random(shape)[:end]
    scores = rng.choice([.05, .1, .3, .5, .6, np.nan], size=shape)[:end]
    scores[0, :5], scores[0, 5:] = .1, .5
    m = SyntheticMarket(rules, scores)
    m.o = 10 + values
    m.c = m.o * (1 + rng.uniform(-.05, .05, shape)[:end])
    m.flag[values < .10] &= ~(m.api.BUY | m.api.STRICT_BUY)
    m.flag[values > .85] &= ~(m.api.SELL | m.api.STRICT_SELL)
    m.flag[values < .33] &= ~(m.api.SELL_C | rules.strict_sc)
    m.flag[values < .22] &= ~m.api.STRICT_BUY
    m.flag[values > .72] &= ~m.api.STRICT_SELL
    m.flag[rng.random(shape)[:end] < .05] = 0
    m.flag[1:3, :5] = rules.flags
    m.new[m.flag == 0] = np.nan
    m.cal["below"] = rng.choice([.1, .8, .95], shape[0])[:end]
    m.cal["inc"] = rng.choice([.3, .85], shape[0])[:end]
    m.p["bias"] = rng.uniform(-.1, .1, shape)[:end]
    return m


def policy_fills(m, delay, strict, check_wealth=False):
    book = m.book(delay=delay, strict=strict)
    t, s = book.tape.signal.to_numpy(), book.tape.s.to_numpy()
    # Stand-in features are available at the original signal close. High volume
    # paired with a weak finish exercises the auction branch in composite rules.
    v = m.o[t, s] - 10
    features = pd.DataFrame(dict(
        s=s, t=t, n20=20, n250=240, vol=v*4, new60=v>.7, through60=v>.8,
        hold_high=v>.7, lock=v>.8, recentlock=v>.9, firstlock=v>.95, openlock=v>.9,
        streak=v*4, highday=v>.4, clv=1-v, r5=.2*v, r20=.3*v, bias=m.p["bias"][t, s],
        quiet=v<.5, lead=v, x20=v, liq=v*1e9, below=m.cal.below.to_numpy()[t],
        upper=v, gap=0., break20=v, break60=v, break250=v, tested=v>.2, new20=v>.15,
    ))
    result = {}
    for plan in m.api.offers(m, book, features, list(m.api.NAMES)):
        result[plan.name] = fills(m.api, book, plan)
        if check_wealth:
            # Includes the independent share-ratio terminal wealth assertion.
            m.api.replay(m, book, plan)
    assert result.keys() == m.api.NAMES.keys()
    return result


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("delay", [0, 1])
def test_all_policy_fills_are_prefix_invariant(rules, strict, delay):
    full = policy_fills(synthetic_prefix(rules, 125), delay, strict, check_wealth=True)
    for name in ("close_vol", "weak10", "quiet5", "twin", "severe", "triple"):
        assert full[name] != full["base"], name
    for end in (4, 5, 9, 16, 20, 26, 37, 42, 58, 64, 73, 82, 99, 109, 118):
        partial = policy_fills(synthetic_prefix(rules, end), delay, strict)
        for name, trades in full.items():
            assert partial[name] == [row for row in trades if row[0] < end], (name, end)

@pytest.mark.parametrize("first,second,up,down",[(12.,9.,1,0),(9.,12.,0,1),(10.,10.,0,0)])
def test_decimal_touch_and_warmup(rules,first,second,up,down):
    from guard_features import outcomes
    market=SyntheticMarket(rules,[.6]*70)
    market.c[3,0]=first
    market.c[4,0]=second
    tape=pd.DataFrame(dict(s=[0],sold=[2]))
    book=SimpleNamespace(tape=tape,hi=70)
    v=outcomes(market,book).iloc[0]
    assert (v.run20,v.fail20)==(up,down)
    assert (v.run60,v.fail60)==(up,down)
    book.hi=61
    assert np.isnan(outcomes(market,book).iloc[0].run60)


def test_one_decision_cluster_not_counted_as_certain(rules):
    num=np.zeros(420)
    den=np.zeros(420)
    num[10]=1.;den[10]=10.
    result=rules.api.inference(num,den)
    assert result["effect"]==pytest.approx(.1)
    assert np.isnan(result["p"]) and np.isnan(result["lo"])


def test_date_pairing_gives_half_credit_for_ties(rules):
    from separation import ranked
    y=np.array([True,False,True,False,True,False])
    score=np.array([3.,1.,.5,.5,0.,.1])
    t=np.array([1,1,3,3,5,5])
    z=ranked(y,score,t)
    assert z["matched"]==pytest.approx(.5)
    assert z["days"]==3

@pytest.mark.parametrize("gap,expected", [(9.09, 68), (9.02, 66), (9.42, 68)])
def test_discount_uses_a_prior_limit_then_rechecks(rules, gap, expected):
    from discount import first_orders
    from discount_live import run_live
    scores = [.6] * 60 + [.1] + [.3] * 29 + [.6] * 8
    scores[80] = .09
    m = SyntheticMarket(rules, scores)
    m.c[60,0] = m.o[61,0] = 12.
    m.c[61:68,0] = [9.,8.8,8.6,8.7,9.,8.8,9.25]
    m.o[66,0] = gap
    m.o[68,0] = 9.22
    m.high = lambda u, s: np.maximum(m.c[u,s],m.o[u,s])
    b = m.book()
    assert list(b.tape.sold)==[61] and list(b.tape.back)==[91]
    plans = {k: fill for k,fill,_ in first_orders(m,b,[True])}
    assert list(plans["turn10"])==[expected]
    assert list(plans["uncapped10"])==[66]
    assert list(next(first_orders(m,b,[False]))[1])==[91]
    for mode, count in [("base",1),("shadow",1),("active",2)]:
        paths,extra = run_live(m,b,mode)
        assert paths.sells.iat[0]==count
        assert extra["fill"].tolist()==([] if mode=="base" else [expected])
    # No look-ahead to the normal recovery day or a future intraday low.
    m.flag[66,0] &= ~rules.api.BUY
    m.c[66,0] = 8.70
    assert list(next(first_orders(m,b,[True]))[1])==[68]
    m.flag[68,0] &= ~rules.api.BUY
    m.c[68:,0] = 11.
    assert list(next(first_orders(m,b,[True]))[1])==[91]


def test_five_minute_filter_checks_calendar_adjustment_and_volume(rules):
    from minute_prices import on_day, SLOTS
    day = np.datetime64("2026-01-05")
    daily = np.array([10.,11.,9.,10.5,48000.])
    expected = daily[:4]*.9
    prices = np.tile([10.,11.,9.,10.5,1000.],(48,1))
    dates = np.tile(day,48)
    data = (dates,SLOTS.copy(),prices.copy())
    assert on_day(data,day,daily,expected)[0]=="complete"
    assert on_day(None,day,daily,expected)[0]=="missing"
    assert on_day(data,day+np.timedelta64(1,"D"),daily,expected)[0]=="outside"
    assert on_day(data,day,daily,expected+[0.,0.,0.,.1])[0]=="scale_mismatch"
    assert on_day(data,day,daily+[0,0,0,0,400],expected)[0]=="volume_mismatch"
    assert on_day(data,day,daily+[0,1,0,0,0],expected)[0]=="ohlc_mismatch"
    data[1][3] = SLOTS[4]
    assert on_day(data,day,daily,expected)[0]=="partial"
