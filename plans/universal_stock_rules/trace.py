"""Read the two independent cash ledgers for a chosen stock. No orders or remote data."""
import argparse
import pandas as pd
from market import OUT
from old_data import HIST

def trades(symbol,period):
    if period=="lifetime":source=OUT/"life_pair_trades.csv"
    elif period=="reserved":source=OUT/"pair_reserved_none_trades.csv"
    else:source=OUT/f"pair_{period}_none_trades.csv"
    chunks=[]
    for g in pd.read_csv(source,chunksize=50000):
        found=g[g.symbol.eq(symbol)&g.leg.isin(["post10","wash_target"])]
        if len(found):chunks.append(found)
    if not chunks:return pd.DataFrame(columns=["symbol","leg","buy","exit","status","trade_return","contribution_on_initial"])
    q=pd.concat(chunks).sort_values(["leg","buy"])
    q["trade_return"]=q.gross_factor-1
    q["contribution_on_initial"]=.5*q.groupby("leg").gross_factor.transform(lambda v:v.cumprod().shift(fill_value=1.))*q.trade_return
    return q[["symbol","leg","buy","exit","status","trade_return","contribution_on_initial"]].sort_values(["buy","leg"])

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("symbol");p.add_argument("--period",default="main",choices=["reserved","old","early","main","extension","screen","continuous","lifetime"])
    args=p.parse_args();q=trades(args.symbol.upper(),args.period)
    print(q.to_string(index=False));print("Net contribution relative to starting account",q.contribution_on_initial.sum())
