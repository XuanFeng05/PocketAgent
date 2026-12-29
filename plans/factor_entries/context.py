"""Exploratory diagnostics, added after seeing calendar-weight sensitivity."""
from measure import inputs, OUT, HORIZONS, np, pd, div, year_inputs, ALL
IDS=[22,30,51,76,86]
BANDS=[0,.01,.05,.1,.2,1.01]
NAMES=["<1%","1~5%","5~10%","10~20%","≥20%"]


def main():
    names,dates,bars=inputs()
    flags=np.load(OUT/"states.npy",mmap_mode="r")
    base=np.load(OUT/"full.npy",mmap_mode="r")
    rows=[]
    for yr in sorted(set(dates.year)):
        left=dates.searchsorted(str(yr)+"-01-01")
        right=dates.searchsorted(str(yr+1)+"-01-01")
        eligible=bars[:,left:right,5]>0
        last_ok=bars[:,max(0,left-1):right-1,5]>0
        if not left:last_ok=np.pad(last_ok,((0,0),(1,0)))
        signals={}
        for k in IDS:
            bit=1<<(k%8)
            z=((flags[:,left:right,k//8]&bit)!=0)&eligible
            prior=(flags[:,max(0,left-1):right-1,k//8]&bit)!=0
            if not left:prior=np.pad(prior,((0,0),(1,0)))
            signals[k]=(div(z.sum(0),eligible.sum(0)),z&last_ok&~prior)
        for hi,h in enumerate(HORIZONS):
            _,ok,net,_,_,_=year_inputs(names,dates,bars,left,right,len(dates),h)
            n=len(net)
            mean=div(net.sum(1),ok.sum(1))
            win=div((net>0).sum(1),ok.sum(1))
            for k in IDS:
                frac,first=signals[k]
                all_rows=base[left:left+n,hi,k]
                new=first[:,:n].T&ok
                new_n=new.sum(1)
                for trigger,ns,w,r in [
                    ("all",all_rows[:,0],all_rows[:,1],all_rows[:,2]),
                    ("first",new_n,((net>0)&new).sum(1),(net*new).sum(1))]:
                    df=pd.DataFrame(dict(t=np.arange(left,left+n),h=h,id=k,trigger=trigger,
                        frac=frac[:n],n=ns,w=w,r=r,dw=win*ns,dr=mean*ns))
                    rows.append(df[df.n>0])
    d=pd.concat(rows,ignore_index=True)
    d["band"]=pd.cut(d.frac,BANDS,right=False,labels=NAMES)
    d["equal"]=(d.r-d.dr)/d.n
    d["date_ret"]=d.r/d.n
    d["date_win"]=d.w/d.n
    frames=[]
    for label,idx in [("full",0),("recent",dates.searchsorted("2022-11-28"))]:
        sub=d[d.t>=idx]
        for keys in [["id","h","trigger"],["id","h","trigger","band"]]:
            g=sub.groupby(keys,observed=True)
            t=g[["n","r","w","dr","dw"]].sum()
            a=t.iloc[:,1:].div(t.n,axis=0).rename(columns=dict(w="wins",r="ret",dr="day_ret",dw="day_wins"))
            a["samples"]=t.n.astype(int)
            a["days"]=g.size()
            a["edge"]=a.ret-a.day_ret
            a["equal_edge"]=g.equal.mean()
            a["equal_ret"]=g.date_ret.mean()
            a["equal_win"]=g.date_win.mean()
            a["period"]=label
            if "band" not in keys:a["band"]="all"
            frames.append(a.reset_index())
    result=pd.concat(frames,ignore_index=True)
    result.to_csv(OUT/"context.csv",index=False,encoding="utf-8-sig")
    f=pd.read_csv(OUT/"screen.csv")
    for r in result.query("period=='full' and trigger=='all' and band=='all'").itertuples():
        ref=f[(f.id==r.id)&(f.h==r.h)].iloc[0]
        assert abs(ref.date_equal_edge-r.equal_edge)<1e-10 and abs(ref.day_edge-r.edge)<1e-10
    print(len(result),"rows")


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from app_layer.research_storage import study_command

    with study_command(OUT):
        main()
