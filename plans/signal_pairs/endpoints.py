"""Retrospective first-to-last pairings. Never supplied to any causal strategy."""
from pair_data import Tape,OUT,np,pd,dump,LONG,SHORT
from pair_engine import Path,entry_flag,close_leg,MODES,BASE,run,frame_legs
from pair_study import PERIODS


def groups(path,lo,hi):
    signs=path.sign[lo:hi]&(LONG|SHORT)
    idx=np.flatnonzero(signs)+lo
    if not len(idx):return []
    split=np.where(np.diff(path.sign[idx]&(LONG|SHORT))!=0)[0]+1
    return [(1 if path.sign[z[0]]&LONG else -1,z) for z in np.split(idx,split)]


def analyze(path,s,lo,hi):
    out=[]
    blocks=groups(path,lo,hi)
    for j,(side,batch) in enumerate(blocks):
        if j+1==len(blocks):break
        reverse=blocks[j+1][1]
        targets=[int(reverse[0]),int(reverse[-1])]
        # The first feasible same-side next-open attempt after the beginning of the run.
        eligible=[int(e) for e in batch if e+1<hi and path.flags[e+1]&entry_flag(side)]
        if not eligible:continue
        e=eligible[0]
        result=dict(s=s,side=side,entry=e+1,signal=e,first_raw=int(batch[0]),
                    repeats=len(batch)-1,exit_repeat=len(reverse)-1,
                    known_end=j+2<len(blocks),next_run=int(blocks[j+2][1][0]) if j+2<len(blocks) else -1)
        for prefix,ts in zip(("first","far"),targets):
            leg=close_leg(path,e+1,side,hi,ts+1,False,"opposite",ts)
            result[prefix+"_signal"]=ts
            result[prefix+"_stop"]=leg[0]
            result[prefix+"_status"]=leg[2]
            result[prefix+"_return"]=leg[5] if leg[2]=="closed" else np.nan
            result[prefix+"_days"]=leg[6]
        out.append(result)
    return out


def main():
    tape=Tape()
    parts=[]
    for s in range(len(tape.symbols)):
        path=Path(tape.bars[s])
        if not len(path.raw[SHORT]) or not len(path.raw[LONG]):continue
        for region in PERIODS:
            lo,hi=tape.periods[region]
            parts.extend(dict(period=region,**x) for x in analyze(path,s,lo,hi))
    f=pd.DataFrame(parts)
    f.to_parquet(OUT/"endpoints.parquet",index=False)
    rows=[]
    for (period,side),x in f.groupby(["period","side"]):
        for option,select in (("observed",pd.Series(True,index=x.index)),
                              ("known_end",x.known_end),("repeated",x.exit_repeat>0),
                              ("repeat_known",(x.exit_repeat>0)&x.known_end)):
            z=x[select&x.far_return.notna()&x.first_return.notna()]
            if not len(z):continue
            rows.append(dict(period=period,side=side,option=option,eligible=int(select.sum()),
                pairs=len(z),different=int((z.far_stop!=z.first_stop).sum()),
                first_win=(z.first_return>1.e-12).mean(),far_win=(z.far_return>1.e-12).mean(),
                first=z.first_return.mean(),far=z.far_return.mean(),
                first_median=z.first_return.median(),far_median=z.far_return.median(),
                first_days=z.first_days.median(),far_days=z.far_days.median(),
                improves=(z.far_return>z.first_return+1.e-12).mean(),
                delta=(z.far_return-z.first_return).mean(),extra_days=(z.far_days-z.first_days).mean()))
    a=pd.DataFrame(rows)
    dump("endpoint_summary",a)
    print(a.query("period=='full'")[["side","option","pairs","different","first_win","far_win",
        "first","far","first_days","far_days"]].round(4).to_string(index=False))


if __name__=="__main__":main()
