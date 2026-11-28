"""Verified local stock panel, turnover in RMB, index signals and ETF executions."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "plans" / "all_ashare"))
from monthly import DATA, J, loadpan, sha

OUT = J / "low_frequency_extension"
OUT.mkdir(exist_ok=True)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def load_assets():
    names, dates, panels = loadpan("all")
    manifest = pd.read_csv(J / "universe.csv")
    assert list(names) == manifest.symbol.tolist()
    amounts = np.full((len(names), len(dates)), np.nan, dtype=np.float32)
    for i, row in enumerate(manifest.itertuples()):
        path = DATA / row.source
        if sha(path) != row.file_sha256:
            raise ValueError(f"Source changed since prior full-market run: {row.symbol}")
        raw = pd.read_parquet(path, columns=["datetime", "amount"])
        indices = dates.get_indexer(pd.to_datetime(raw.datetime))
        keep = indices >= 0
        amounts[i, indices[keep]] = raw.amount.to_numpy()[keep]
    def market_file(symbol):
        return next((DATA / "market_parts").glob(f"bucket=*/{symbol}/daily_none.parquet"))
    index_path = market_file("000300_SH")
    etf_path = market_file("510300_SH")
    index = pd.read_parquet(index_path).set_index("datetime").sort_index().reindex(dates)
    fund = pd.read_parquet(etf_path).set_index("datetime").sort_index()
    actions = pd.read_parquet(J / "market_actions.parquet")
    fund_actions = actions[actions.symbol.eq("510300.SH")].sort_values("date")
    steps = np.ones(len(fund))
    tested = []
    for event in fund_actions.itertuples():
        date = pd.to_datetime(str(event.date))
        if date <= fund.index[0] or date > dates[-1]:
            continue
        if event.category != 1 or event.bonus or event.rights or event.cash < 0:
            raise ValueError(f"Review ETF corporate action on {date}")
        off = fund.index.get_loc(date)
        prev = fund.close.iat[off - 1]
        steps[off] *= (prev - event.cash / 10) / prev
        tested.append((off, prev - event.cash / 10))
    factor = np.r_[np.cumprod(steps[:0:-1])[::-1], 1.]
    etf = fund.copy()
    for key in ["open", "high", "low", "close"]:
        etf[key] = fund[key] * factor
    for off, reference in tested:
        np.testing.assert_allclose(etf.close.iat[off] / etf.close.iat[off - 1],
                                   fund.close.iat[off] / reference, rtol=1e-12)
    assert etf.close.iloc[-1] == fund.close.iloc[-1]
    assert np.isfinite(index.close.loc["2012":]).all()
    hashes = {p.name if p.suffix != ".parquet" else str(p.relative_to(DATA)) : sha(p)
              for p in (index_path, etf_path)}
    for path in [J / "universe.csv", J / "market_actions.parquet", J/"all"/"index.json", *(J/"all").glob("*.npy")]:
        hashes[str(path.relative_to(J))] = sha(path)
    write_json(OUT / "inputs.json", {"hashes": hashes, "stock_source_files_verified": len(names),
                                      "etf_cash_actions_verified": len(tested)})
    return names, dates, panels, amounts, index.close.to_numpy(), etf.reindex(dates)
