"""First retests of the actual event cost line. Hold each line fixed until the day's close."""
import numpy as np
import pandas as pd
from shocks import HERE,OUT,BASE,J,PRIOR,PREVIOUS,load,sources,calendar_mask
from data import DATA

NAMES=("fixed","anchored","quiet","relative","recross","failed","timed","fixed_quiet")


def main():
    names,ds,p=load(BASE/"lifetime");mother=np.load(OUT/"bits.npy",mmap_mode="r")
    raw=np.memmap(PREVIOUS/"raw_lifetime.bin",mode="r",dtype="<f8",shape=(len(ds),len(names)))
    ew=pd.read_csv(BASE/"lifetime/market.txt",sep=" ").ew_return.to_numpy();normal=calendar_mask(ds)
    u=pd.read_csv(J/"universe.csv").set_index("symbol")
    tape=np.lib.format.open_memmap(OUT/"anchor_bits.npy",mode="w+",dtype="<u4",shape=mother.shape)
    valid_sessions=invalid_sessions=usable_mothers=total_mothers=0
    for j,name in enumerate(names):
        d=pd.read_parquet(DATA/u.at[name,"source"],columns=["datetime","amount","volume","open","high","low"]).set_index("datetime").reindex(ds)
        amount=d.amount.to_numpy();volume=d.volume.to_numpy();good=p["volume"][j]>0
        with np.errstate(divide="ignore",invalid="ignore"):
            vw=amount/volume;adj=vw*p["open"][j]/raw[:,j]
        ok=good&(volume>0)&(amount>0)&np.isfinite(adj)&(vw>=d.low.to_numpy()-.015)&(vw<=d.high.to_numpy()+.015)
        valid_sessions+=int(ok.sum());invalid_sessions+=int((good&~ok).sum())
        events=np.flatnonzero(mother[j]&1);total_mothers+=len(events);out=np.zeros(len(ds),np.uint32)
        for event,next_event in zip(events,np.r_[events[1:],len(ds)]):
            if not ok[event]:continue
            usable_mothers+=1
            fixed=adj[event];money=amount[event];units=money/fixed
            fired=0;under=False
            for t in range(event+1,min(event+21,next_event,len(ds))):
                if not ok[t] or not normal[t]:break
                line=money/units
                c=p["close"][j,t];l=p["low"][j,t];touched=l<=line*(1+1e-10);held=c>=line*(1-1e-10)
                fix=l<=fixed*(1+1e-10) and c>=fixed*(1-1e-10)
                thin=volume[t]<=volume[event]*.5
                if t>=event+2:
                    conditions=(fix,touched and held,touched and held and thin,touched and held and c/p["close"][j,t-1]>1+ew[t],
                                under and held,touched and not held,t==event+5,fix and thin)
                    for b,signal in enumerate(conditions):
                        if signal and not (fired&(1<<b)):out[t]|=1<<b;fired|=1<<b
                under=under or not held
                money+=amount[t];units+=amount[t]/adj[t]
        tape[j]=out
    tape.flush()
    rows=[]
    for y in sorted(set(ds.year)):
        sample=tape[:,ds.year==y]
        for bit,k in enumerate(NAMES):rows.append(dict(year=y,rule=k,signals=int(np.count_nonzero(sample&(1<<bit)))))
    pd.DataFrame(rows).to_csv(HERE/"anchor_counts.csv",index=False,encoding="utf-8-sig")
    from shocks import dump
    dump(HERE/"cost_basis_coverage.json",dict(valid_quote_days=valid_sessions,invalid_or_missing_vwap=invalid_sessions,
                                             mother_events=total_mothers,usable_mothers=usable_mothers))
    for stage in ("main","old","reserved","lifetime"):
        folder,_,clock=sources(stage);ids=pd.Index(names).get_indexer((folder/"names.txt").read_text().split())
        ix=ds.get_indexer(pd.to_datetime(pd.read_csv(OUT/f"calendar_{clock}.txt",sep=" ").date))
        with (OUT/f"anchor_{clock}.bin").open("wb") as stream:
            for a in range(0,len(ix),64):np.ascontiguousarray(tape[np.ix_(ids,ix[a:a+64])].T,dtype="<u4").tofile(stream)
    print(usable_mothers,total_mothers,valid_sessions,invalid_sessions)


if __name__=="__main__":main()
