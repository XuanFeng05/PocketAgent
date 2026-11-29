"""Offline, per-name research lookup; no quote download and no live account connection."""
import json
import pandas as pd
from market import HERE,OUT
from pairs import CASES

PERIODS=["reserved","old","early","main","extension","continuous","screen","lifetime"]
POLS=["pair_post10","pair_spring_post","post10_wallet","spring_wallet_floor","ma60","hold"]


def main():
    names=set();data={}
    for stage in PERIODS:
        if stage=="lifetime":
            frame=pd.read_parquet(OUT/"lifetime_stocks.parquet")
            frame=frame[frame.rule.isin(POLS)]
        else:
            a=pd.read_parquet(OUT/f"pair_{stage}.parquet");b=pd.read_parquet(OUT/f"wallet_{stage}.parquet")
            c=pd.read_parquet(OUT/f"{stage}.parquet")
            frame=pd.concat([a[a.rule.isin(POLS[:2])],b[b.rule.isin(POLS[2:4])],c[c.rule.isin(POLS[4:])]],ignore_index=True)
        frame=frame[frame["mode"]==0]
        for r in frame.itertuples():
            names.add(r.symbol)
            if r.quoted:
                data.setdefault(r.symbol,{}).setdefault(POLS.index(r.rule),{})[PERIODS.index(stage)]=[
                    round(r.nav-1,7),round(r.mdd,7),int(r.buys),int(r.exposed),int(r.quoted),int(r.start_ready),
                    None if pd.isna(r.anchor) else r.anchor, round(r.years_to_cutoff,6) if stage=="lifetime" and pd.notna(r.years_to_cutoff) else None]
    payload={"data":data,"codes":sorted(names)}
    html=(HERE/"lookup_template.html").read_text(encoding="utf-8").replace("__PAYLOAD__",json.dumps(payload,separators=(",",":")))
    (OUT/"stock_lookup.html").write_text(html,encoding="utf-8")
    print("lookup codes",len(names),"local bytes",len(html.encode()))


if __name__=="__main__":main()
