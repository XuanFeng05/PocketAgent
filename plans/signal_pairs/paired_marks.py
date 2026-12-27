"""Only vary the exit on identical openings, using a common observation endpoint."""
from pair_data import Tape,OUT,np,pd,dump,VALID,BLOCK,BUY_C,SELL_C,SHORT,LONG,NORMAL,FEE
from pair_engine import Path,close_leg,profit,next_item
from pair_study import PERIODS

HORIZONS=(5,10,20,60,120,250)
SIDES={1:"long",-1:"short"}


def common(path,entry,side,h,opp,soft):
    # From the opening to close H, count the entry day as day 1. Do not
    # move the evaluation date because an order could not be filled on H.
    end=entry+h
    if next_item(path.barriers,entry,end)<end:return None
    exit_tick=end-1
    mark=path.trading[path.trading.searchsorted(end)-1]
    px=path.c[mark]
    baseline=profit(side,px/path.o[entry])
    residual=not(path.flags[exit_tick]&(SELL_C if side==1 else BUY_C))
    choices=[]
    for levels in [opp,soft]:
        j=next_item(levels,entry,exit_tick)
        if j>=exit_tick:
            choices.extend([0,0,baseline])
            continue
        leg=close_leg(path,entry,side,end,j+1,False,"signal",j)
        choices.extend([1,int(leg[2]=="closed"),leg[5]])
    return [baseline,int(residual),*choices]


def main():
    tape=Tape()
    original=pd.read_parquet(OUT/"legs.parquet",filters=[
            ("rule","in",["reverse","time20","time60"]),("mode","!=","switch")])
    data=[]
    for s,g in original.groupby("s"):
        path=Path(tape.bars[s])
        for r in g.itertuples():
            hi=tape.periods[r.period][1]
            opp=path.raw[SHORT if r.side==1 else LONG]
            soft=path.raw["either"] if r.side==1 else opp
            for h in (HORIZONS if r.rule=="reverse" else (int(r.rule[4:]),)):
                if r.entry+h>hi:continue
                v=common(path,r.entry,r.side,h,opp,soft)
                if v is not None:
                    data.append((r.period,r.rule,s,r.signal,r.entry,r.side,h,*v))
    cols="period entries s signal entry side h fixed residual fired closed capped weak_trigger weak_filled weak".split()
    a=pd.DataFrame.from_records(data,columns=cols)
    a.to_parquet(OUT/"paired.parquet",index=False)
    rows=[]
    for (period,entries,side,h),v in a.groupby(["period","entries","side","h"]):
        for k in (["capped","weak"] if side==1 else ["capped"]):
            diff=v[k]-v.fixed
            n=len(v)
            hit=v.closed>0 if k=="capped" else v.weak_filled>0
            count=int(hit.sum())
            g=v.assign(delta=diff).groupby("signal")
            rows.append(dict(period=period,entries=entries,side=side,h=h,alternative=k,n=n,dates=v.signal.nunique(),
                triggered=int(v.fired.sum() if k=="capped" else v.weak_trigger.sum()),
                executed=count,share=count/n,fixed=v.fixed.mean(),net=v[k].mean(),
                delta=diff.mean(),date_delta=g.delta.mean().mean(),matched_only=diff[hit].mean(),
                helped=(diff>1.e-9).sum(),hurt=(diff< -1.e-9).sum(),
                turned_win=((v.fixed< -1.e-9)&(v[k]>1.e-9)).sum(),
                turned_loss=((v.fixed>1.e-9)&(v[k]<-1.e-9)).sum(),
                fixed_win=(v.fixed>1.e-12).mean(),win=(v[k]>1.e-12).mean(),
                med=v[k].median(),base_loss20=(v.fixed<=-.2).mean(),loss20=(v[k]<=-.2).mean(),
                unfilled_at_mark=int(v.residual.sum())))
    d=pd.DataFrame(rows)
    dump("paired_summary",d)
    print(d.query("period=='full' & h in [20,60]")[
        "entries side h alternative n executed fixed net delta fixed_win win".split()].round(6).to_string(index=False))


if __name__=="__main__":main()
