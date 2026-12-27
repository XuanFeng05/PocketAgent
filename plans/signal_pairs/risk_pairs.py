"""Separate terminal marks, tail risk, causal exits, and uncertainty in same-start comparisons."""
from pair_data import Tape,OUT,np,pd,dump,VALID,SELL,BUY,SELL_C,BUY_C,BLOCK,JUMP,SHORT_OK,FEE
from pair_engine import profit
from uncertainty import segments
import time

KEYS=("reverse","quiet3","soft","cap20","cap60","time20","time60","asym","weak60","local","weak_asym")


def ledger():
    return pd.concat([pd.read_parquet(OUT/name,filters=[("period","==","full"),("mode","!=","switch"),
        ("rule","in",list(KEYS))]) for name in ["legs.parquet","variants.parquet"]],ignore_index=True)


def route(v,row):
    # Day of the open exit contributes only the sale/cover, never the later close.
    if row.status=="isolated":return (np.nan,)*8
    a=row.entry
    end=row.stop+int(row.style=="close")
    c=v["cl"][a:end]
    valid=(v["flag"][a:end]&VALID)!=0
    path=profit(row.side,c[valid]/v["op"][row.entry])
    if row.style=="open":path=np.r_[path,row.net]
    # One unit of starting reference capital. For short trades this can fall below zero.
    peak=np.maximum.accumulate(np.maximum(1.,1.+path))
    draw=(1.-(1.+path)/peak).max()
    worst=min(0.,path.min())
    best=max(0.,path.max())
    later=np.nan;lift=np.nan
    if row.status=="closed" and row.style=="open" and row.reason=="opposite":
        r=row.stop;z=r+19
        if z<len(v) and (v["flag"][z]&VALID) and not (v["flag"][r:z+1]&BLOCK).any():
            # Direct underlying comparison. No second real round trip is simulated.
            later=row.side*(v["cl"][z]/v["op"][r]-1.)
            lift=profit(row.side,v["cl"][z]/v["op"][a])-row.net
    assert np.isclose(row.net,path[-1],atol=1.e-12)
    return worst,best,draw,later,lift,int((~valid).sum()),int(worst<=-1),int((v["flag"][a]&SHORT_OK)>0)


def study(tape):
    legs=ledger().sort_values(["s","entry"]).reset_index(drop=True)
    marks=[]
    for r in legs.itertuples():marks.append(route(tape.bars[r.s],r))
    risk=pd.DataFrame(marks,columns="mae mfe draw after20 lift20 gaps broke open_ok".split())
    a=pd.concat([legs,risk],axis=1)
    a["meta"]=tape.symbols.metadata.to_numpy()[a.s]
    a["entry_date"]=tape.days[a.entry]
    a["year"]=a.entry_date.str[:4].astype(int)
    a["year_signal"]=tape.days[a.signal]
    a["symbol"]=tape.symbols.symbol.to_numpy()[a.s]
    a["name"]=tape.symbols.name.fillna("").to_numpy()[a.s]
    a.to_parquet(OUT/"risk.parquet",index=False)
    rows=[];years=[]
    for (rule,side),g in a.groupby(["rule","side"]):
        f=g[g.net.notna()].copy()
        for tag,sub in [
            ("all",f),("closed",f[f.status=="closed"]),("live",f[f.status!="closed"]),
            ("clean",f[(f.meta)&(f.jump==0)&(f.status!="stale")]),
            ("quotes",f[(f.gaps==0)&(f.jump==0)]),
            ("latest",f[f.year>=2022]),("before",f[f.year<2022]),
            ("signal",f[(f.reason=="opposite")&(f.status=="closed")])]:
            if sub.empty:continue
            extra=sub[sub.after20.notna()]
            rows.append(dict(rule=rule,side=side,scope=tag,n=len(sub),mean=sub.net.mean(),
              median=sub.net.median(),win=(sub.net>1.e-12).mean(),med_days=sub.days.median(),
              mean_days=sub.days.mean(),hit20=(sub.mae<=-.20).mean(),loss20=(sub.net<=-.20).mean(),
              hit50=(sub.mae<=-.50).mean(),broke=int(sub.broke.sum()),loss_all=int((sub.net<=-1.).sum()),
              median_mae=sub.mae.median(),median_dd=sub.draw.median(),
              dd90=sub.draw.quantile(.90),tail=sub.net.nsmallest(max(1,int(np.ceil(.05*len(sub))))).mean(),
              extension_n=len(extra),after20=extra.after20.mean(),lift=extra.lift20.mean(),
              timely=(extra.after20<0).mean() if len(extra) else np.nan,
              fee30=np.mean(profit(side,sub.ratio,.003)),finance6=(sub.net-(.06*sub.days/250 if side==-1 else 0)).mean()))
        for year,sub in f.groupby("year"):
            years.append(dict(rule=rule,side=side,year=year,n=len(sub),closed=(sub.status=="closed").sum(),
                win=(sub.net>1.e-12).mean(),net=sub.net.mean(),median=sub.net.median(),days=sub.days.median(),
                below20=(sub.net<=-.2).mean(),worst=sub.net.min()))
    dump("risk_summary",pd.DataFrame(rows))
    dump("cohorts",pd.DataFrame(years))
    print(pd.DataFrame(rows).query("scope=='all' & rule in ['reverse','cap20','cap60','local','weak60']")[
     "rule side n win mean hit20 broke median_dd extension_n after20 timely".split()].round(4).to_string(index=False))


def blocks(tape):
    # Calendar blocks include days without signals, denominators are recomputed on each draw.
    paired=pd.read_parquet(OUT/"paired.parquet")
    rows=[]
    for (period,key,h,side),f in paired.groupby(["period","entries","h","side"]):
        if h not in [20,60]:continue
        lo,hi=tape.periods[period]
        for choice in (("capped","weak") if side==1 else ("capped",)):
            x=f.assign(delta=f[choice]-f.fixed)
            a=x.groupby("signal").delta.agg(["size","sum"])
            ix=a.index.to_numpy()-lo
            days=hi-lo-h
            assert ix.min()>=0 and ix.max()<days
            raw=np.zeros((days,2),float)
            raw[ix]=a.to_numpy()
            best_removed=(a["sum"].sum()-a["sum"])/(len(x)-a["size"])
            for length in (120,250):
                rng=np.random.default_rng(2725+days+length)
                starts=rng.integers(days,size=(10000,(days+length-1)//length))
                lens=np.full(starts.shape[1],length)
                lens[-1]=days-(len(lens)-1)*length
                cum=np.vstack([np.zeros((1,2)),np.cumsum(np.vstack([raw,raw]),axis=0)])
                total=(cum[starts+lens]-cum[starts]).sum(axis=1)
                samp=total[total[:,0]>0]
                u=samp[:,1]/samp[:,0]
                ci=np.quantile(u,[.025,.975])
                rows.append(dict(period=period,entries=key,h=h,side=side,alternative=choice,length=length,
                  n=len(f),events=len(a),trials=len(u),delta=x.delta.mean(),lo=ci[0],hi=ci[1],
                  worst_omit=best_removed.min(),dates_changed=(a["sum"].abs()>1.e-10).sum()))
    out=pd.DataFrame(rows)
    dump("paired_ci",out)


if __name__=="__main__":
    m=Tape()
    blocks(m)
    study(m)
