"""Keep raw trigger counts and own-price requirements on each date; randomize which eligible stocks trigger."""
import sys

import numpy as np
import pandas as pd

from peer_data import BASE,HERE,OUT,PREVIOUS,features,load,sources
from run_peer import execute,summarize


def make(count=10):
    names,dates,p=load(BASE/"lifetime")
    climate=pd.read_csv(BASE/"lifetime/market.txt",sep=" ")
    _,five,twenty,own=features(p,climate.ew_return.to_numpy())
    original=np.load(OUT/"signals.npy",mmap_mode="r")
    quarters=dates.to_period("Q");groups=np.load(OUT/"groups.npz")
    cols=[0,1,5,6];total=0;latest=-1
    dates_by_clock={}
    for stage in ("main","old","reserved","lifetime"):
        folder,_,clock=sources(stage)
        sy=(folder/"names.txt").read_text().split()
        ix=pd.Index(names).get_indexer(sy)
        ds=pd.to_datetime(pd.read_csv(PREVIOUS/f"before_{clock}.txt",sep=" ",usecols=["date"]).date)
        dates_by_clock[clock]=(ix,dates.get_indexer(ds))
    for seed in range(count):
        output=np.zeros(original.shape,dtype=np.uint16);latest=-1
        for t,day in enumerate(dates):
            if seed and not ("2022"<=str(day.date())<"2026"):continue
            q=quarters[t].ordinal
            if q!=latest:
                can=(groups[str(q)+"p"]>=0).sum(axis=1)>=5;latest=q
            r5=five[:,t];r20=twenty[:,t];conditions=[
                (r5>=-.04)&(r5<=.01),r5>=.03,(r20>=-.08)&(r20<=.02),np.isfinite(r20)&(r5>0)&((own[:,t]&2)>0)]
            for bit,condition in zip(cols,conditions):
                n=int(np.count_nonzero(original[:,t]&(1<<bit)))
                if not n:continue
                elig=np.flatnonzero(can&condition)
                assert len(elig)>=n
                rng=np.random.default_rng([52091,seed,t,bit])
                picked=rng.choice(elig,n,replace=False)
                output[picked,t]|=1<<bit
                if not seed:total+=n
        if not seed:
            np.save(OUT/"matched.npy",output)
        for clock,(ix,ts) in dates_by_clock.items():
            if seed and clock!="present":continue
            path=OUT/(f"matched_signals_{clock}.bin" if not seed else f"random{seed}_{clock}.bin")
            with path.open("wb") as stream:
                for k in range(0,len(ts),64):
                    np.ascontiguousarray(output[np.ix_(ix,ts[k:k+64])].T,dtype="<u2").tofile(stream)
    return total


def sensitivity():
    import subprocess
    from concurrent.futures import ThreadPoolExecutor
    from peer_data import R
    def trial(seed):
        folder,market,clock=sources("main");label=f"random{seed}"
        out=OUT/f"{label}.csv";events=OUT/f"{label}_trades.csv"
        tape=OUT/(f"random{seed}_{clock}.bin" if seed else f"matched_signals_{clock}.bin")
        subprocess.run([str(R/"runtime_layer/tmp/peer_book.exe"),str(folder),str(market/"market.txt"),str(OUT/f"days_{clock}.txt"),
                        str(tape),"2022","2025-12-31",str(out),str(events),"none","primary"],check=True)
        d=pd.read_csv(out,low_memory=False)
        return [dict(seed=seed,**r) for r in summarize(d,"main",4,"2025-12-31") if r["sample"]=="inception"]
    with ThreadPoolExecutor(max_workers=2) as pool:rows=[r for group in pool.map(trial,range(10)) for r in group]
    pd.DataFrame(rows).to_csv(HERE/"random_seeds.csv",index=False,encoding="utf-8-sig")


if __name__=="__main__":
    if "--sensitivity" in sys.argv:sensitivity()
    else:print("Date-matched raw triggers",make())
