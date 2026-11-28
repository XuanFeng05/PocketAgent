"""Build only the pre-2011 monthly warm-up from verified local daily price files."""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "all_ashare"))
from monthly import DATA, J, R, loadpan, sha, write

OUT = J / "triple_month_week"
OUT.mkdir(exist_ok=True)


def prepare():
    symbols, dates, panel = loadpan("all")
    manifest = pd.read_csv(J / "universe.csv")
    assert list(symbols) == manifest.symbol.tolist()
    calendar = pd.read_parquet(R / "runtime_layer/data/market_parts/_global/trade_calendar.parquet")
    sessions = pd.DatetimeIndex(calendar.loc[calendar.is_trading_day, "date"]).as_unit("ns")
    idx = sessions.get_indexer(dates)
    assert (idx >= 0).all() and idx[-1] + 1 < len(sessions)
    month_end = dates.to_period("M") != sessions[idx + 1].to_period("M")
    np.savetxt(OUT/"month_end.txt", month_end, fmt="%d")
    assert not month_end[-1]   # November still has a trading session after the data cutoff.

    action_path = J / "market_actions.parquet"
    actions = pd.read_parquet(action_path)
    grouped = {s: g.sort_values("date") for s,g in actions[actions.category.isin([1,11,12,13,14,15])].groupby("symbol")}
    months = pd.period_range("2000-01","2010-12",freq="M")
    seed = np.full((len(months),len(symbols)),np.nan)
    checked = 0
    resets = 0
    for j,row in enumerate(manifest.itertuples()):
        if row.first >= "2011-01-01" or not row.used_rows:
            continue
        path = DATA / row.source
        if sha(path) != row.file_sha256:
            raise ValueError(f"Source changed for {row.symbol}")
        raw = pd.read_parquet(path,columns=["datetime","close","volume"]).set_index("datetime").sort_index()
        first = np.flatnonzero(np.isfinite(panel["close"][j]))[0]
        anchor = dates[first]
        cut = raw.loc[:anchor]
        assert cut.index[-1] == anchor
        orig = cut.close.to_numpy()
        scale = panel["close"][j,first] / orig[-1]
        steps = np.ones(len(cut))
        day = cut.index.strftime("%Y%m%d").to_numpy(dtype=np.int32)
        reset = 0
        if row.symbol in grouped:
            for event in grouped[row.symbol].itertuples():
                if event.date < 20000101 or event.date > day[-1]:
                    continue
                i = day.searchsorted(event.date)
                if i == 0:
                    continue
                if event.category != 1:
                    reset = max(reset,int(event.date))
                    continue
                factor = ((orig[i-1] - event.cash/10 + event.rights * event.rights_price/10)
                          / (orig[i-1] * (1 + (event.rights + event.bonus)/10)))
                if not np.isfinite(factor) or factor <= 0:
                    reset = max(reset,int(event.date))
                    continue
                steps[i] *= factor
        if reset:
            resets += 1
        normalized = orig * np.r_[np.cumprod(steps[:0:-1])[::-1],1.] * scale
        tradable = (day >= max(20000101,reset)) & (day < 20110101) & (cut.volume.to_numpy()>0)
        hist = pd.Series(normalized[tradable],index=cut.index[tradable].to_period("M"))
        monthly = hist.groupby(level=0).last().reindex(months)
        seed[:,j] = monthly.to_numpy()
        checked += 1
    seed.astype("<f8").tofile(OUT/"seed.bin")
    for n in range(1,11):
        ids = sorted(range(len(symbols)),key=lambda j:hashlib.sha256(f"{n}|{symbols[j]}".encode()).digest())
        np.savetxt(OUT/f"order_{n}.txt",np.array(ids),fmt="%d")
    hashes = {p.name:sha(p) for p in [action_path,J/"universe.csv",J/"all"/"bars.bin",J/"all"/"calendar.txt",OUT/"seed.bin",OUT/"month_end.txt"]}
    write(OUT/"inputs.json",dict(months=len(months),prehistory_sources_checked=checked,
                                  prehistory_special_resets=resets,hashes=hashes))
    print("Monthly seed",seed.shape,"verified sources",checked,"symbols with prehistory",np.isfinite(seed).any(axis=0).sum(),flush=True)


if __name__=="__main__":
    prepare()
