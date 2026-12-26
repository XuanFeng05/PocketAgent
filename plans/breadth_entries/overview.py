"""Prospectively specified primary experiment, gate and timing contrasts."""
import sys
from engine import (Study,OUT,np,pd,dates,anchors,confirm,screen,confirm_names,HORIZONS)

ORIGINAL=("now","dip","frozen")
PASS=("now","pass","frozen")
PROPOSAL=("recover","pass","under")
TIMING=["lag1","lag3","lag5","narrow","majority","up60","turn2","third","rally","strong","rebound"]
PLANS={
    "baseline":ORIGINAL, "no_spike":PASS,
    "wait_only":("recover","dip","frozen"), "wait_low":("recover","dip","loose"),
    "wait_keep":("recover","pass","keep"), "proposal":PROPOSAL,
    "market_now":("now","all","frozen"), "market_wait":("recover","all","frozen"),
    "fresh":("recover","pass","fresh"), "remain":("recover","pass","remain"),
    "turn":("recover","pass","turn"), "above_open":("recover","pass","red"),
    "in_green":("recover","pass","positive"), "efi_turn":("recover","pass","efi"),
    "bull_half":("recover","pass","mid"), "liquid":("recover","ordinary","liquid"),
    **{m:(m,"pass","under") for m in TIMING},
}
GATES={**{f"b{n}":("base",n/100) for n in (10,15,20,25,30,40)},
       **{key:(key,.20) for key in ("atr","rsi","alt","below","selloff","decline","dual","two","reset")}}


def summarize(d,by):
    def perf(g):
        g=g.sort_values("t")
        taken=g[g.traded>0]
        if not len(taken):
            return pd.Series(dict(events=len(g),trades=0,cash=0.,carry=0.,writeoff=0.))
        v=taken.ret
        x=dict(events=len(g),trades=len(taken),proposed=g.proposed.sum(),filled=g.filled.sum(),
            names=g.marked.sum(),avg_names=taken.marked.mean(),profitable=int((v>0).sum()),
            hit=(v>0).mean(),beat=(taken.edge>0).mean(),edge_wins=int((taken.edge>0).sum()),
            lag=taken.lag.mean(),ret=v.mean(),med=v.median(),q10=v.quantile(.10),
            worst=v.min(),best=v.max(),neg10=(v<-.1).mean(),wins=taken.wins.mean(),
            market=taken.market.mean(),mwin=taken.mwin.mean(),edge=taken.edge.mean(),
            peer=taken.peer.mean(),tail=taken["tail"].mean(),cash=g.cash.mean(),
            carry=g.carry.mean(),writeoff=g.writeoff.mean(),strict=taken.local_strict.mean(),
            strict_edge=taken.strict_edge.mean(),clean_edge=taken.clean_edge.mean(),clip_edge=taken.clip_edge.mean(),
            omit_best=(v.sum()-v.max())/(len(v)-1) if len(v)>1 else np.nan,
            worst_date=taken.loc[v.idxmin(),"date"])
        return pd.Series(x)
    rows=[]
    for group,g in d.groupby(by,dropna=False,sort=False):
        keys=group if isinstance(group,tuple) else (group,)
        rows.append({**dict(zip(by,keys)),**perf(g).to_dict()})
    return pd.DataFrame(rows)


def intervals():
    if "--old" in sys.argv:return ["old","old1","old2"]
    return ["full","early","middle","late","recent"]


def save(frame,name):
    part="past_" if "--old" in sys.argv else ""
    frame.to_csv(OUT/(part+name+".csv"),index=False,encoding="utf-8-sig",float_format="%.12g")


def run():
    s=Study()
    f=s.f
    rows=[]
    for period in intervals():
        left,right=dates(s.m,period)
        for h in HORIZONS:
            for t in anchors(f,left,right,h,0):
                rows.append(dict(period=period,clock="original",plan="baseline",
                                 **s.scheduled(t,h,*ORIGINAL)))
            for t in anchors(f,left,right,h,5):
                for plan,params in PLANS.items():
                    rows.append(dict(period=period,clock="matched",plan=plan,
                                     **s.scheduled(t,h,*params)))
                    if h in (20,60):
                        rows.append(dict(period=period,clock="fixed_end",plan=plan,
                                         **s.scheduled(t,h,*params,common=True)))
            print(period,h,len(rows),flush=True)
    d=pd.DataFrame(rows)
    save(d,"timing_events")
    summary=summarize(d,["period","h","clock","plan"])
    save(summary,"timing")
    if "--old" not in sys.argv:
        a=d[d.clock.eq("original")&d.period.isin(["full","recent"])].copy()
        b=pd.read_csv(OUT.parent/"factor_entries_20261127/episodes.csv")
        z=a.merge(b,on=["period","date","h"],suffixes=("","_saved"),validate="one_to_one")
        assert len(z)==len(a)==len(b)
        for k in ["ret","wins","edge"]:
            assert np.allclose(z[k],z[k+"_saved"],atol=1e-12,rtol=0)
        print("validated original dates and returns",len(z))
    # Vary only the market gate, not the eligibility definition of the discount.
    rows=[]
    for period in intervals():
        left,right=dates(s.m,period)
        for gate,(key,level) in GATES.items():
            for t in anchors(f,left,right,20,5,key,level):
                for plan,params in {"baseline":ORIGINAL,"proposal":PROPOSAL}.items():
                    rows.append(dict(period=period,gate=gate,plan=plan,**s.scheduled(t,20,*params)))
    d=pd.DataFrame(rows)
    save(d,"gate_events")
    save(summarize(d,["period","gate","plan"]),"gates")
    print("gate cases",len(d))


if __name__=="__main__":
    run()
