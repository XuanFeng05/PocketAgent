"""Secondary diagnostic only: drawdown spanning consecutive, disjoint market windows.

Link the already-computed equal-weight observations. Every window starts at one;
cash in gaps has zero return. No new buy is created and nothing is resized inside
any window. Terminal marks are valuations, not guaranteed liquidation proceeds.
"""
from evaluate import Ledger,LOOKUP,SLICES,PATHS,OUT,np,pd,H,drawdown
from extra import Extra
from symmetry import Symmetry
import base64
import gzip
import json


def curve_details(marks,times,prior):
    # marks is time (sessions) x market events. Day 20 in one episode is
    # strictly before day 1 of the next, even in back-to-back episodes.
    assert (times[1:,0]>times[:-1,-1]).all()
    end=1+marks[-1]
    levels=np.r_[1,np.cumprod(end)[:-1]]
    trace=np.r_[1,((marks.T+1)*levels[:,None]).reshape(-1)]
    clock=np.r_[np.array([prior]),times.ravel()]
    dd=1-trace/np.maximum.accumulate(trace)
    i=int(dd.argmax())
    k=int(trace[:i+1].argmax())
    trough=float(dd[i])
    recovered=np.flatnonzero(trace[i:]>=trace[k])
    return dict(drawdown=trough,peak=clock[k],trough=clock[i],
                recovery=clock[i+recovered[0]] if len(recovered) else "",
                index_end=trace[-1],window_geomean=trace[-1]**(1/len(end))-1,
                above15=int((dd>.15).sum())),trace[1:]


def run():
    s=Ledger();x=Extra(s);y=Symmetry(s)
    keys=[*LOOKUP,*x.mapping,*y.defs]
    assert len(set(keys))==len(keys)==368
    rows=[]
    series=[];second=[];records={}
    dtype=np.dtype([("net","<f4"),("day","u1"),("reason","u1"),("style","u1"),
                    ("signal","u1"),("locked","u1")])
    for i,key in enumerate(keys):
        for order in PATHS:
            direct=y.make(key,mode=order) if key in y.defs else x.make(key,order)
            marks=s.mean(direct.path)
            (series if order==PATHS[0] else second).append(marks.T)
            tape=np.zeros(len(s.e),dtype=dtype)
            tape["net"]=direct.path[-1];tape["day"]=direct.day;tape["reason"]=direct.reason
            tape["signal"]=direct.signal;tape["locked"]=direct.locked
            tape["style"]=direct.execution+4*direct.gap+8*direct.residual
            records[key+"_"+order]=base64.b64encode(gzip.compress(tape.tobytes(),compresslevel=3,mtime=0)).decode("ascii")
            for p in SLICES:
                keep=s.events["is_"+p].to_numpy()
                stats,trace=curve_details(marks[:,keep],s.t["dates"][keep],s.events.loc[keep,"date"].iloc[0])
                rows.append(dict(period=p,order=order,rule=key,
                         mean_return=marks[-1,keep].mean(),max_window=drawdown(marks[:,keep]+1).max(),**stats))
        if not i%60:print(i,flush=True)
    frame=pd.DataFrame(rows)
    b=frame[frame.rule=="hold20"].set_index(["period","order"])
    frame=frame.join(b[["drawdown","index_end"]],on=["period","order"],rsuffix="_ref")
    frame["improved"]=(frame.drawdown<frame.drawdown_ref-1e-8)&(frame.index_end>frame.index_end_ref+1e-8)
    frame.to_csv(OUT/"linked.csv",index=False)
    for key in keys:
        if records[key+"_low_first"]==records[key+"_high_first"]:
            del records[key+"_high_first"]
    (OUT/"replays.json").write_text(json.dumps(records,separators=(",",":")),encoding="utf8")
    np.savez(OUT/"daypaths.npz",keys=np.array(keys),paths=np.asarray(series),high=np.asarray(second))
    print(frame[frame.improved].groupby(["period","order"]).size())


if __name__=="__main__":run()
