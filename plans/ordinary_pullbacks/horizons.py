"""Compare longer holding periods on the same executable shadow-entry stream."""
from concurrent.futures import ThreadPoolExecutor
import subprocess

import numpy as np
import pandas as pd

from research import HERE,OUT,PERIODS,R,sources,summarize,dump


def period(tag):
    a,b,y=PERIODS[tag];folder,market,clock=sources(tag)
    names=pd.Index((folder/"names.txt").read_text().split())
    ds=pd.Index(pd.read_csv(OUT/f"calendar_{clock}.txt",sep=" ",usecols=["date"]).date)
    assert ds.is_unique and names.is_unique
    tape=np.zeros((len(ds),len(names)),dtype=np.uint8)
    for bit,filename in enumerate(("events","auction_trades")):
        log=pd.read_csv(OUT/f"{filename}_{tag}.csv",usecols=["symbol","entry"])
        date=ds.get_indexer(log.entry);sym=names.get_indexer(log.symbol)
        assert min(date.min(),sym.min())>=0
        tape[date,sym]|=1<<bit
        assert np.count_nonzero(tape&(1<<bit))==len(log)
    path=OUT/f"horizon_entries_{tag}.bin";tape.tofile(path)
    result=OUT/f"long_{tag}.csv"
    subprocess.run([str(R/"runtime_layer/tmp/ordinary_horizon.exe"),str(folder),str(market/"market.txt"),
                    str(OUT/f"calendar_{clock}.txt"),str(path),a,b,str(result)],check=True)
    d=pd.read_csv(result,low_memory=False);d.to_parquet(OUT/f"long_{tag}.parquet",index=False)
    checks=[]
    for prefix,rule,control in [("","turn5","pull_short"),("auction_","auction2_close","auction_short")]:
        ref=pd.read_parquet(OUT/f"{prefix}{tag}.parquet",filters=[("rule","==",rule),("mode","==",0),("account","==","alone")]).set_index("symbol")
        ours=d[(d.rule==control)&(d["mode"]==0)&(d.account=="alone")].set_index("symbol").loc[ref.index]
        checks.append(float((ours.nav-ref.nav).abs().max()))
        for field in ("nav","mdd","buys"):np.testing.assert_allclose(ours[field],ref[field],atol=1e-10,rtol=1e-10)
    return summarize(d,tag,y,b,tag=="lifetime"),checks


def main():
    with ThreadPoolExecutor(max_workers=2) as pool:results=list(pool.map(period,["main","early","old","reserved","extension","lifetime"]))
    rows=[r for group,_ in results for r in group]
    pd.DataFrame(rows).to_csv(HERE/"longer_holds.csv",index=False,encoding="utf-8-sig")
    dump(HERE/"long_controls.json",dict(panels=len(results)*2,max_short_control_error=max(x for _,es in results for x in es)))


if __name__=="__main__":main()
