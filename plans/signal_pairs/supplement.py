"""Exploratory variants after observing the long wait to the first reverse signal."""
from pair_engine import Policy,Path,MODES,run,frame_legs,FAILED
from pair_data import data,Tape,OUT,np,pd,bit,shock,tradable,take,LONG,dump
from pair_study import PERIODS,pack,measures,summarize
import time

EXTRA=[
  Policy("asym","多 20 日，空 60 日",cap=20,short_cap=60),
  Policy("swap","多 60 日，空 20 日",cap=60,short_cap=20),
  Policy("local","弱信号只平仓，强信号可反手",sell="soft",local_cover=True),
  Policy("weak20","弱信号只平仓，上限 20 日",sell="soft",local_cover=True,cap=20),
  Policy("weak60","弱信号只平仓，上限 60 日",sell="soft",local_cover=True,cap=60),
  Policy("weak_asym","弱信号只平仓，多 20 空 60",sell="soft",local_cover=True,cap=20,short_cap=60),
  Policy("status60","多单遇正常量也平仓，空单只等强反向，上限 60 日",sell="soft",cap=60),
  Policy("quiet60","反向后等 3 日安静，上限 60 日",cap=60,delay=3)
]
EXTRA_BY_NAME={r.name:r for r in EXTRA}


def local_conditions(tape):
    m=data()
    conditions=np.zeros(tape.bars.shape,bool)
    for t in range(m.end):
        a=m.bar[t]
        criteria=bit(a,22)&~shock(a)&tradable(a)
        conditions[:,t]=take(-a["d"],criteria)
    assert np.array_equal(conditions&tape.cal.gate.to_numpy()[None,:],(tape.bars["signal"]&LONG)>0)
    np.save(OUT/"local.npy",conditions)
    print("local oversold",int(conditions.sum()),flush=True)
    return conditions


def main():
    tape=Tape()
    conditions=local_conditions(tape)
    parts=[];start=time.monotonic()
    for region in PERIODS:
        lo,hi=tape.periods[region]
        jobs=[(r,m) for r in EXTRA for m in MODES] if region=="full" else [
              (r,m) for r in EXTRA for m in ("long","short") if r.name in ("asym","local","weak60","weak_asym")]
        batch=[]
        for s,x in enumerate(tape.bars):
            path=Path(x)
            path.raw["local"]=np.flatnonzero(conditions[s])
            for r,mode in jobs:
                records,_=run(path,s,lo,hi,r,mode)
                batch.extend(records)
            if len(batch)>=120000:
                parts.append(pack(batch,region));batch=[]
        if batch:parts.append(pack(batch,region))
        print("variant",region,round(time.monotonic()-start,2),flush=True)
    all_runs=pd.concat(parts,ignore_index=True)
    all_runs.to_parquet(OUT/"variants.parquet",index=False)
    rows=[]
    for (region,rule,mode,side),f in all_runs.groupby(["period","rule","mode","side"]):
        closed=f.status.eq("closed")
        live=f.status.isin(["marked","stale"])
        priced=f.net.notna()
        for name,k in [("closed",closed),("marked",priced),("live",live)]:
            if not k.any():continue
            rows.append(dict(period=region,rule=rule,mode=mode,side=side,view=name,total=len(f),
                closed=int(closed.sum()),open_count=int(live.sum()),unpriced=int((~priced).sum()),
                stale_count=int((f.status=="stale").sum()),waits=int((f.reason.str.startswith("waiting")).sum()),
                by_signal=int((closed&f.reason.isin(["opposite","quiet"])).sum()),
                deadline=int((closed&f.reason.eq("time")).sum()),**measures(f[k])))
    d=pd.DataFrame(rows)
    dump("variant_summary",d)
    dump("variant_policies",pd.DataFrame([r.__dict__ for r in EXTRA]))
    print(d.query("period=='full' & view=='marked' & mode=='switch'")[
        ["rule","side","n","win","net","mean_days","loss20","borrow6"]].round(5).to_string(index=False))


if __name__=="__main__":main()
