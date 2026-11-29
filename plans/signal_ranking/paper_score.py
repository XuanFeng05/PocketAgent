"""Score already eligible future candidates; has no broker, price downloader or order submission."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent


def rank_snapshot(frame,config):
    features=config["features"]
    expected=["signal_date","symbol",*features]
    missing=set(expected)-set(frame.columns)
    if missing:raise ValueError("Missing columns: "+", ".join(sorted(missing)))
    x=frame[expected].copy()
    if x.empty or x.signal_date.isna().any() or x.signal_date.nunique()!=1 or x.symbol.duplicated().any() or x.symbol.isna().any():
        raise ValueError("Expected one close date and distinct eligible symbols")
    date=pd.Timestamp(x.signal_date.iloc[0])
    if pd.isna(date) or date!=date.normalize() or date<=pd.Timestamp(config["as_of"]) or len(x)>20:
        raise ValueError("Expected a later signal close and at most 20 already eligible candidates")
    a=x[features].to_numpy(dtype=float)
    if not np.isfinite(a).all():raise ValueError("Features must be finite at the signal close")
    ordinal=x.quarter_rank.to_numpy()*20
    if (np.abs(ordinal-np.rint(ordinal))>1e-9).any() or len(set(np.rint(ordinal)))!=len(x) or min(ordinal)<1 or max(ordinal)>20:
        raise ValueError("quarter_rank must be distinct original low-volatility rank / 20")
    x["score"]=((a-np.asarray(config["mean"]))/np.asarray(config["scale"]))@np.asarray(config["coef"])
    x["fixed_priority"]=x.quarter_rank.rank(method="first").astype(int)
    order=x.sort_values(["score","quarter_rank"],ascending=[False,True]).index
    x.loc[order,"shadow_priority"]=np.arange(1,len(x)+1)
    x["shadow_priority"]=x.shadow_priority.astype(int)
    return x[["signal_date","symbol","fixed_priority","shadow_priority","score"]].sort_values("fixed_priority")


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("snapshot",type=Path);args=ap.parse_args()
    config=json.loads((HERE/"forward_freeze.json").read_text(encoding="utf-8"))
    print(rank_snapshot(pd.read_csv(args.snapshot,dtype={"symbol":str}),config).to_csv(index=False),end="")
