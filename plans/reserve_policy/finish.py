"""Close the registered same-stock and confirmation omission checks."""
import numpy as np
import pandas as pd

from study_policy import HERE, OUT, PERIODS, annual_span, inputs, replay, schedule, summarize


def accounts(model, period):
    data = pd.read_parquet(OUT / f"{model}_{period}.parquet",
                           filters=[("mode", "==", 3), ("ready", "==", 1)],
                           columns=["symbol", "rule", "account", "nav", "mdd"])
    years = annual_span(*PERIODS[period])
    result = {}
    for key, group in data.groupby(["rule", "account"]):
        stocks = group.set_index("symbol", verify_integrity=True).sort_index()
        result[key] = (stocks.nav.pow(1 / years).sub(1).gt(.20).astype(int) +
                       2 * stocks.mdd.le(.15).astype(int))
    return result


def paired():
    rows = []
    for model in ("actual", "reaction", "funding", "extended"):
        old, new = [accounts(model, tag) for tag in ("middle", "main")]
        ref = new["base", "base"]
        same = ref.index.intersection(old["base", "base"].index)
        assert old.keys() == new.keys() and len(same)
        for (rule, account), now in new.items():
            # Leave hindsight exclusions and lock-up controls out of the candidate table.
            if rule.startswith(("no_", "renew_no")) or account.startswith(("cash", "no_conflict", "pre_exit")):
                continue
            if rule == "base" and model != "actual":
                continue
            past = old[rule, account]
            assert now.index.equals(ref.index) and past.index.equals(old["base", "base"].index)
            passed = now.eq(3)
            gains = [int((passed & ref.eq(i)).sum()) for i in (2, 1, 0)]
            lost = int((~passed & ref.eq(3)).sum())
            assert passed.sum() == ref.eq(3).sum() + sum(gains) - lost
            a, b = past.loc[same].eq(3), passed.loc[same]
            rows.append(dict(model=model, rule=rule, account=account, common=len(same),
                             middle_n=len(past), middle_pass=past.eq(3).sum(),
                             middle_common=a.sum(), main_common=b.sum(), both=(a & b).sum(),
                             main_n=len(now), main_pass=passed.sum(), gained_return=gains[0],
                             gained_drawdown=gains[1], gained_both=gains[2], lost=lost))
    pd.DataFrame(rows).to_csv(HERE / "same_stock.csv", index=False, encoding="utf-8-sig")


def omissions():
    days, _, core = inputs()
    events = pd.read_csv(HERE / "confirmed_dates.csv")
    idx = days.get_indexer(pd.to_datetime(events.confirmation_buy))
    assert min(idx) >= 0 and len(set(idx)) == len(events) and len(events) + 2 <= 62
    labels = ["keep"] + events.announcement.tolist() + ["omit_2024"]
    flags = np.zeros(len(days), dtype=np.uint64)
    for i, t in enumerate(idx):
        bits = (1 << len(labels)) - 1
        bits ^= 1 << (i + 1)
        if days[t].year == 2024:
            bits ^= 1 << (len(labels) - 1)
        flags[t] = bits
    schedule(core, flags, "confirmed_drop")
    without = core.copy()
    without.loc[without.date.str.startswith("2024") & without.nat_pre_both.gt(0), "nat_pre_both"] = 0
    schedule(without, flags & np.uint64(1), "confirmed_holiday")
    rows = []
    for period in ("main", "all"):
        start, end = PERIODS[period]
        original = pd.read_parquet(OUT / f"extended_{period}.parquet",
                                   filters=[("mode", "==", 3), ("rule", "in", ["persist10", "no_2024"])])
        for name, keys in (("confirmed_drop", labels), ("confirmed_holiday", ["no_2024_holidays"])):
            d = replay(start, end, f"{name}_{period}", name, batch=len(keys))
            if name == "confirmed_drop":
                for k, rule in [(0, "persist10"), (len(keys)-1, "no_2024")]:
                    for acct in ("alone", "plus50"):
                        def metrics(x, key):
                            return x[(x.rule == key) & (x.account == acct)].set_index("symbol").sort_index()[["nav", "mdd"]]
                        pd.testing.assert_frame_equal(metrics(d, f"s{k}"), metrics(original, rule),
                                                      check_exact=False, atol=1e-10, rtol=1e-10)
            for row in summarize(d, period, start, end):
                if row["sample"] != "inception" or row["rule"] == "base":
                    continue
                key = keys[int(row.pop("rule")[1:])]
                if key[:1].isdigit() and not start <= key <= end:
                    continue
                rows.append(dict(omission=key, **row))
    pd.DataFrame(rows).to_csv(HERE / "confirmation_omissions.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    paired()
    omissions()
