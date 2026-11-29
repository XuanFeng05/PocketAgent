"""Verify the historical inputs, funded controls, minute archive identity and principal decision numbers."""
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
import duckdb
import numpy as np
import pandas as pd
from shocks import HERE,OUT,BASE,PREVIOUS,J,PERIODS,sources,sha,dump
from data import DATA


def main():
    prior=json.loads((HERE.parent/"staged_recovery/verification.json").read_text(encoding="utf-8"))
    assert prior["source_universe"]==sha(J/"universe.csv")
    hashes={}
    for stage in ("main","old","reserved","lifetime"):
        f,market,clock=sources(stage);raw=J/"indicator_selection/raw_open.bin" if clock=="present" else PREVIOUS/f"raw_{clock}.bin"
        h={k:sha(file) for k,file in [("price_wire",f/"bars.bin"),("symbols",f/"names.txt"),("climate",market/"market.txt"),
              ("calendar",f/"calendar.txt"),("raw_open",raw)]}
        assert all(prior["inputs"][stage][k]==val for k,val in h.items())
        h.update({key:sha(OUT/f"{key}_{clock}.bin") for key in ("bits","anchor","intraday","quantiles")});hashes[stage]=h
    eligible=set(pd.read_csv(J/"universe.csv").symbol)
    with duckdb.connect(str(DATA/"market_catalog.duckdb"),read_only=True) as conn:
        quotes=conn.execute("select symbol,shard_path from market_shards where freq='5min' and adjust='none' and status='completed' order by symbol").fetchall()
    quotes=[(s,DATA/path) for s,path in quotes if s in eligible]
    def fingerprint(pair):return pair[0]+" "+sha(pair[1])
    with ThreadPoolExecutor(max_workers=3) as pool:minute_digest=hashlib.sha256("\n".join(pool.map(fingerprint,quotes)).encode()).hexdigest()
    coverage=pd.read_csv(HERE/"minute_coverage.csv").iloc[0]
    assert len(quotes)==coverage.shards==5223 and coverage.ohlc==1012478
    annual=pd.read_csv(HERE/"rolling_four_years.csv").query("sample=='inception' and rule=='volume_gap100'")
    final=annual[annual.window!="latest"]
    assert len(annual)==27 and ((final.cagr>.20)&(final.mdd<=.15)).sum()==1
    s=pd.read_csv(HERE/"spring_gap_results.csv")
    row=s.query("period=='main' and sample=='inception' and mode==3 and account=='exit' and rule=='volume_gap100'").iloc[0]
    assert (row.n,row.positive,row.joint)==(4375,4275,1796)
    assert .2<row.cagr<.2001 and .1106<row.mdd<.1108
    for f in ("results","anchor_results","intraday_results","sell_results","regular_results","regular_frozen_results",
              "spring_results","regular_follow_results","spring_follow_results","regular_gap_results","spring_gap_results"):
        z=pd.read_csv(HERE/f"{f}.csv")
        assert set(z.period)==set(PERIODS) and set(z["mode"])==set(range(5)),f
    # Two separate implementations of locking the funds until the original exit.
    frozen_checks=0;greatest=0.
    for tag in PERIODS:
        a=pd.read_parquet(OUT/f"regular_frozen_{tag}.parquet")
        b=pd.read_parquet(OUT/f"sell_{tag}.parquet")
        for x,y in [("base","base"),("sell10","limit10_full"),("sell10half","limit10_half"),("close_volume","volume_full"),
                    ("close_half","volume_half"),("close_breakout","breakout_full")]:
            z=a[a.rule==x].set_index(["symbol","mode"]).sort_index();g=b[b.rule==y].set_index(z.index.names).sort_index()
            assert z.index.equals(g.index)
            for k in ("nav","mdd","sells","buys"):
                diff=(z[k]-g[k]).abs().max()
                assert diff<1e-7,(tag,x,k,diff)
                greatest=max(greatest,float(diff))
            frozen_checks+=len(z)
    trades=pd.read_csv(HERE/"trace_summary.csv").query("period=='main' and rule=='volume_gap100'").iloc[0]
    assert (trades.sales,trades.affected)==(1181,1080)
    # The frozen and free entry sets need not coincide. Their headline counts are recorded separately.
    check=pd.read_csv(HERE/"target_transitions.csv").query("period=='main' and mode==3").iloc[0]
    assert check.current==check.prior+check.gained-check.lost==1796
    assert len(pd.read_csv(HERE/"transfers.csv"))==3 and (OUT/"stock_lookup.html").stat().st_size>1000000
    checks={k:json.loads((HERE/f"{k}.json").read_text(encoding="utf-8")) for k in ["feature_checks","ledger_checks","synthetic_checks","randomization","cost_basis_coverage"]}
    dump(HERE/"verification.json",dict(universe_sha256=sha(J/"universe.csv"),input_panels=hashes,minute_shard_count=len(quotes),
          minute_shards_sha256=minute_digest,frozen_ledger_rows=frozen_checks,frozen_max_error=greatest,independent=checks,
          aggregate_tables={f.name:sha(f) for f in sorted(HERE.glob("*.csv"))}))
    print("Verified all market panels, minute inputs, fixed-entry controls, equal-length windows and trade records.")


if __name__=="__main__":main()
