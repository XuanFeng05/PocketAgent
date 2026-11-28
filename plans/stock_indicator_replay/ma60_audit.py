"""Reconcile the 002290.SZ example with explicitly labelled execution conventions."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "all_ashare"))
from monthly import DATA, J, loadpan
OUT = J/"stock_indicator_replay"
OUT.mkdir(exist_ok=True)
START, END = "2025-11-28", "2026-11-27"


def prices(symbol="002290.SZ"):
    sy, dates, data = loadpan("all")
    j = sy.tolist().index(symbol)
    df = pd.DataFrame({k:data[k][j] for k in ["open","high","low","close","volume"]},index=dates)
    df = df[df.volume.gt(0)].copy()
    df["ma60"] = df.close.rolling(60).mean()
    df["live_line"] = df.close.shift(1).rolling(59).mean()
    df["above"] = df.close > df.ma60
    df["cross"] = df.above.astype(int).diff()
    return df


def minute_groups(df):
    folder=DATA/"market_parts/bucket=801/002290_SZ"
    five=pd.read_parquet(folder/"5min_none.parquet").set_index("datetime").sort_index().loc[START:END]
    five.index=five.index.as_unit("ns")
    raw=pd.read_parquet(folder/"daily_none.parquet").set_index("datetime").loc[START:END]
    bars=five.groupby(five.index.normalize()).agg({"open":"first","high":"max","low":"min","close":"last"})
    assert bars.index.equals(raw.index) and not five.index.duplicated().any()
    assert (five.groupby(five.index.normalize()).size()==48).all()
    np.testing.assert_allclose(bars,raw[bars.columns],rtol=1e-10)
    factor=(df.close.loc[raw.index]/raw.close).reindex(five.index.normalize()).to_numpy()
    adj=five[["open","high","low","close"]].mul(factor,axis=0)
    return {day:block.to_numpy() for day,block in adj.groupby(adj.index.normalize())}


def audit_case(df, method, bps, initial="cash", minutes=None):
    rate = bps/10000
    cash, units = 1., 0.
    entry = 0.
    entered = None
    forced = False
    trades, curve = [], []
    previous_above = bool(df.loc[START,"above"])
    pending = int(df.loc[START,"cross"])
    def buy(t, px, reason):
        nonlocal units,cash,entered,entry
        if units or cash <= 0: return
        units,cash,entered,entry=cash/(px*(1+rate)),0.,t,px
        trades.append((t,"B",px,reason,0.))
    def sell(t, px, reason):
        nonlocal units,cash,forced
        if not units: return
        if t==entered:
            forced=True
            return
        cash,units,forced=units*px*(1-rate),0.,False
        trades.append((t,"S",px,reason,px/entry*(1-rate)/(1+rate)-1))
    first=df.loc[START]
    if (initial=="in_state" and first.above) or (method=="signal_close" and pending>0):
        buy(pd.Timestamp(START),first.close,"anchor")
    curve.append((pd.Timestamp(START),cash+units*first.close))
    for r in df.loc[START:END].iloc[1:].itertuples():
        day=r.Index
        if forced:
            sell(day,r.open,"deferred T+1")
        if units and r.open<=entry*.9:
            sell(day,r.open,"gap stop")
        if method=="next_open":
            if pending>0: buy(day,r.open,"up-cross")
            elif pending<0: sell(day,r.open,"down-cross")
        if method in ("OHLC","OLHC","5m_OHLC","5m_OLHC"):
            line=r.live_line
            bars=minutes[day] if method.startswith("5m_") else [(r.open,r.high,r.low,r.close)]
            for opening,high,low,closing in bars:
                if units and opening<=entry*.9: sell(day,opening,"gap stop")
                above=opening>line
                if above and not previous_above: buy(day,opening,"opening cross")
                if not above and previous_above: sell(day,opening,"opening cross")
                points=[opening,high,low,closing] if method.endswith("OHLC") else [opening,low,high,closing]
                for a,b in zip(points,points[1:]):
                    if b>a and a<=line<b:
                        buy(day,line,"intraday cross")
                    if b<a:
                        triggers=[]
                        if b<line<=a: triggers.append((line,"intraday cross"))
                        if units and b<=entry*.9<=a: triggers.append((entry*.9,"stop"))
                        if triggers:
                            px,reason=max(triggers)
                            sell(day,px,reason)
                previous_above=closing>line
        else:
            if units and r.low<=entry*.9:
                sell(day,entry*.9,"stop")
            if method=="signal_close":
                if r.cross>0: buy(day,r.close,"up-cross")
                if r.cross<0: sell(day,r.close,"down-cross")
        pending=int(r.cross)
        curve.append((day,cash+units*r.close))
    nav=np.array([q for _,q in curve]); peak=np.maximum.accumulate(np.r_[1.,nav])[1:]
    additive=sum(r[-1] for r in trades if r[1]=="S")
    if units: additive+=df.loc[END,"close"]/(entry*(1+rate))-1
    result=dict(method=method,bps=bps,initial=initial,total=nav[-1]-1,arithmetic_trade_sum=additive,
                mdd=float((1-nav/peak).max()),buys=sum(r[1]=="B" for r in trades),sells=sum(r[1]=="S" for r in trades))
    return result,trades,curve


def main():
    df=prices()
    minutes=minute_groups(df)
    print(df.loc[[START,END],["open","close","ma60","cross"]])
    results,logs,curves=[],[],[]
    for method in ["next_open","signal_close","OHLC","OLHC","5m_OHLC","5m_OLHC"]:
        for initial in ["cash","in_state"]:
            for bps in [0,10]:
                metrics,ts,cs=audit_case(df,method,bps,initial,minutes)
                results.append(metrics)
                logs.extend([(method,initial,bps,*t) for t in ts])
                curves.extend([(method,initial,bps,*c) for c in cs])
    pd.DataFrame(results).to_csv(OUT/"ma60_execution.csv",index=False)
    pd.DataFrame(logs,columns=["method","initial","bps","date","side","price","reason","closed_return"]).to_csv(OUT/"ma60_trades.csv",index=False)
    pd.DataFrame(curves,columns=["method","initial","bps","date","nav"]).to_csv(OUT/"ma60_curves.csv",index=False)
    print(pd.DataFrame(results).round(5).to_string(index=False))


if __name__=="__main__":
    main()
