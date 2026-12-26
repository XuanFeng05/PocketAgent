"""Synthetic, portable offline tests. No private data or broker integration."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from app_layer.backend.signal_controller import Library, normalize, closed_periods, intraday, validate_prices
from app_layer.backend.json_utils import dumps_json
from feature_layer.technical_snapshot import indicators, frame_snapshot
from strategy_layer.technical_signal import daily_signals, outcomes


def candles(n=500):
    dates=pd.bdate_range("2021-01-04",periods=n)+pd.Timedelta(hours=15)
    close=20+np.arange(n)*.08+np.sin(np.arange(n)*.4)*.4
    return pd.DataFrame(dict(open=close-.055,high=close+.11,low=close-.24,close=close,
                             volume=np.full(n,25000.)),index=dates)


@pytest.mark.parametrize("code,expected",[("002230","002230.SZ"),("sz.002230","002230.SZ"),("SH600519","600519.SH"),
                                           (" 000001.sz ","000001.SZ"),("688981","688981.SH")])
def test_normalize(code,expected):
    assert normalize(code)==expected


@pytest.mark.parametrize("s",["","../600519","002290.BJ","sh600519.SZ","60051","abc123456","１２３４５６"])
def test_invalid_code(s):
    with pytest.raises(ValueError):normalize(s)


def test_weekly_and_daily_available_only_after_close():
    cal=pd.bdate_range("2021-01-04",periods=510)
    d=candles()
    w=closed_periods(d,cal,"W-FRI")
    base=daily_signals(d,w)
    for n in (187,206,338,345):
        part=d.iloc[:n].copy()
        ww=closed_periods(part,cal,"W-FRI")
        assert ww.index.max()<=part.index[-1]
        assert ww.index.max().weekday()==4
        pd.testing.assert_frame_equal(daily_signals(part,ww),base.iloc[:n],check_freq=False)
        pd.testing.assert_frame_equal(indicators(part),indicators(d).iloc[:n],check_freq=False)
    assert {"buy","hold"}.issubset(set(base.signal))
    assert base.iloc[:120].signal.eq("none").all()


def test_records_end_at_last_matured_bar():
    d=candles()
    cal=d.index.normalize()
    signal=pd.DataFrame(dict(signal="hold",eligible=True),index=d.index)
    for z in outcomes(d,signal,cal):
        n=z["horizon"]
        ii=np.arange(0,len(d)-n,n)
        ret=d.close.values[ii+n]*.999/(d.open.values[ii+1]*1.001)-1
        stats=z["same"]
        assert len(ii)==stats["n"]
        assert stats["wins"]==int((ret>0).sum())
        assert stats["rate"]==pytest.approx((ret>0).mean(),abs=.00001)
        assert stats["mean"]==pytest.approx(ret.mean(),abs=.00001)
        assert stats["ci"][0]<=stats["rate"]+.00001<=stats["ci"][1]+.00002
        assert pd.Timestamp(stats["last"])<=cal[-1]
    small=outcomes(d.iloc[:18],signal.iloc[:18],cal)
    assert all(z["same"]["rate"] is None and z["same"]["ci"] is None for z in small)
    assert small[-1]["same"]["n"]==0


def test_nontrading_gaps_and_flat_fills_are_not_windows():
    d=candles(33);cal=d.index.normalize()
    s=pd.DataFrame(dict(signal="hold",eligible=False),index=d.index)
    s.iloc[[0,10,20,32],1]=True
    d.loc[d.index[1],"high"]=d.loc[d.index[1],"low"]
    keep=np.arange(len(d))!=13
    assert outcomes(d[keep],s[keep],cal)[0]["same"]["n"]==1


def test_votes_exclude_atr_and_insufficient_averages():
    z=frame_snapshot(candles(120),"日线")
    assert z["signs"][7] is None and sum(z["votes"]["ta"])<=11
    assert sum(z["votes"]["ma"])==10
    assert z["ma"][-1]==[None]*4
    assert len(z["pivots"])==5 and len(z["pivots"][0])==7
    json.loads(dumps_json(z))


def test_minute_lunch_gap_and_partial_days():
    d=candles(2)
    ix=pd.date_range("2021-01-04 09:35",periods=24,freq="5min").append(
        pd.date_range("2021-01-04 13:05",periods=24,freq="5min"))
    ix=ix.append(ix[:2]+pd.Timedelta(days=1))
    q=pd.DataFrame(dict(open=20-.055,high=20+.11,low=20-.24,close=20.,volume=100.),index=ix)
    frames,warnings=intraday(q,d,pd.Series(1.,index=d.index.normalize()))
    assert len(frames["5m"])==48 and len(warnings)>=1
    assert frames["60m"].index.strftime("%H:%M").tolist()==["10:30","11:30","14:00","15:00"]
    assert len(frames["15m"])==16 and "5h" not in frames
    with pytest.raises(ValueError):validate_prices(q.iloc[[0,0]])


def test_local_library_rebases_without_future_quotes(tmp_path: Path):
    root=tmp_path/"runtime_layer/data/market_parts"
    daily=root/"bucket=000/000001_SZ"
    daily.mkdir(parents=True)
    (root/"_global").mkdir()
    bars=candles(270)
    bars.index=bars.index.normalize()
    pd.DataFrame({"date":bars.index,"is_trading_day":True}).to_parquet(root/"_global/trade_calendar.parquet")
    bars.rename_axis("datetime").reset_index().to_parquet(daily/"daily_pre.parquet")
    raw=bars.copy()
    raw.loc[raw.index[:200],["open","high","low","close"]]*=2
    raw.rename_axis("datetime").reset_index().to_parquet(daily/"daily_none.parquet")
    lib=Library(tmp_path)
    cut=raw.index[199]
    z=lib.load("000001",str(cut.date()))
    assert z["plan"]["price"]==pytest.approx(raw.close.iloc[199],abs=.00001)
    assert z["frames"]["day"]["n"]==200
    assert all(v["asof"]<=str(cut.date())+" 15:00" for v in z["frames"].values())
    assert "5m" not in z["frames"]
    with pytest.raises(ValueError):lib.load("000001","2030-05-01")
    with pytest.raises(ValueError):lib.load("000002")
    assert json.loads(dumps_json(z))["symbol"]=="000001.SZ"
