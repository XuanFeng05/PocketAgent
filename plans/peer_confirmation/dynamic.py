from concurrent.futures import ThreadPoolExecutor
import subprocess

import numpy as np
import pandas as pd

from peer_data import HERE,OUT,PERIODS,R,sources,summarize,dump


def run(stage):
    folder,market,clock=sources(stage);a,b,y=PERIODS[stage];path=OUT/f"exits_{stage}.csv"
    subprocess.run([str(R/"runtime_layer/tmp/peer_book.exe"),str(folder),str(market/"market.txt"),str(OUT/f"days_{clock}.txt"),
                    str(OUT/f"signals_{clock}.bin"),a,b,str(path),str(OUT/f"trades_exits_{stage}.csv"),"none","exits"],check=True)
    d=pd.read_csv(path,low_memory=False);d.to_parquet(OUT/f"exits_{stage}.parquet",index=False)
    ours=d[d.rule=="sync_original"].set_index(["symbol","account","mode"]).sort_index()
    ref=pd.read_parquet(OUT/f"{stage}.parquet",filters=[("rule","==","sync")]).set_index(["symbol","account","mode"]).sort_index()
    assert ours.index.equals(ref.index)
    for col in ("nav","mdd","buys"):np.testing.assert_allclose(ours[col],ref[col],atol=1e-11,rtol=1e-11)
    return summarize(d,stage,y,b,stage=="lifetime")


def main():
    with ThreadPoolExecutor(max_workers=2) as pool:rows=[r for block in pool.map(run,["main","extension","early","old","reserved","lifetime"]) for r in block]
    pd.DataFrame(rows).to_csv(HERE/"dynamic_exits.csv",index=False,encoding="utf-8-sig")


if __name__=="__main__":main()
