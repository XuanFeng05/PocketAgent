"""Independent signal/prefix checks and complete next-quarter account parity on four cutoffs."""
import hashlib
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from data import HERE,J,OUT,R,RULES,calendar,dump,loadpan
sys.path.insert(0,str(HERE.parent/"stock_indicator_replay"))
from validate import signals as pandas_signals


def file_prefix(path,prefix):
    count=prefix.stat().st_size
    a=hashlib.sha256();b=hashlib.sha256()
    with path.open("rb") as f,prefix.open("rb") as p:
        while count:
            n=min(count,1024*1024);x=f.read(n);y=p.read(n)
            if len(x)!=n or len(y)!=n:raise ValueError("Short prefix")
            a.update(x);b.update(y);count-=n
    assert a.digest()==b.digest()
    return a.hexdigest()


def main():
    names,dates,pan=loadpan("all")
    ends=np.flatnonzero(calendar(dates)|(dates==dates[-1]))
    n=len(names)
    sig=np.memmap(OUT/"full_signals.bin",dtype="i1",mode="r",shape=(len(dates),n,6))
    prefixN=dates.get_loc("2021-12-31")+1
    assert (OUT/"prefix_signals.bin").stat().st_size==prefixN*n*6
    hashes={key:file_prefix(OUT/f"full_{key}.bin",OUT/f"prefix_{key}.bin") for key in ("signals","cum","quarter")}
    positions=np.unique(np.r_[np.random.default_rng(2290).choice(n,45,replace=False),list(names).index("002290.SZ")])
    for j in positions:
        f=pd.DataFrame({k:pan[k][j] for k in ("open","high","low","close","volume")},index=dates)
        calc=pandas_signals(f).reindex(columns=RULES).fillna(0).to_numpy(dtype=np.int8)
        calc[(f.volume.gt(0).cumsum()<100).to_numpy()]=0
        np.testing.assert_array_equal(calc,sig[:,j,:])
    f=pd.read_parquet(OUT/"features.parquet");out=pd.read_parquet(OUT/"next_quarter.parquet")
    selected=["2013-12-31","2021-12-31","2025-09-30","2026-09-30"]
    def check(day):
        t=dates.get_loc(day);j=np.searchsorted(ends,t);end=str(dates[ends[j+1]].date())
        destination=OUT/("quarter_check_"+day)
        subprocess.run([str(R/"runtime_layer/tmp/selection_stock.exe"),str(J/"all"),day,end,str(destination),"002290.SZ"],check=True)
        ref=pd.read_csv(str(destination)+"_stocks.csv")
        ref=ref[(ref["mode"]==1)&ref.rule.isin(RULES)&(ref.at_start==1)].pivot(index="symbol",columns="rule",values="nav")
        g=f.loc[f.t==t,["symbol","j"]].merge(out[out.t==t],on="j").set_index("symbol")
        diff=np.abs(g[list(RULES)].to_numpy()-(ref.loc[g.index,list(RULES)].to_numpy()-1))
        assert diff.max()<1e-10
        # Recompute selection eligibility/ordering without any post-formation columns.
        v=pan["volume"][:,:t+1];a=np.load(OUT/"amount.npy",mmap_mode="r")[:,:t+1]
        mask=(v[:,-253:]>0).all(axis=1)&((v[:,:ends[j-4]+1]>0).sum(axis=1)>=100)&(a[:,-20:]>0).all(axis=1)&np.isfinite(a[:,-20:]).all(axis=1)
        ids=np.flatnonzero(mask)
        from formation import neutral_order
        ties=neutral_order(names,1);liq=np.median(a[ids,-20:],axis=1)
        chosen=ids[np.lexsort((ties[ids],-liq))[:(len(ids)+1)//2]]
        assert set(chosen)==set(g.j)
        return {"date":day,"symbol_rules":int(diff.size),"max_error":float(diff.max())}
    with ThreadPoolExecutor(max_workers=2) as pool:checks=list(pool.map(check,selected))
    result=dict(prefix_to="2021-12-31",prefix_hashes=hashes,signal_symbols=len(positions),
                daily_signal_values=len(positions)*len(dates)*6,quarter_checks=checks)
    dump(OUT/"signal_audit.json",result)
    print(result)


if __name__=="__main__":main()
