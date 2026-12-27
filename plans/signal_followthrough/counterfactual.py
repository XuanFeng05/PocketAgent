"""What is special about picking the losing names to wait longer?

The shuffled control gives the analytical mean across all uniform within-date
permutations of the extension decision among stocks still eligible after D19.
Only a post-hoc attribution. Time-matched controls are outcome diagnostics.
"""
from frozen import load_batch, np,pd,save,read,Tape,profit,OUT
from follow import More,all_outcomes,CAT
from fixed_comparison import periods
from catalogue import Plan
from uncertainty import segments


def split(b,ref,ctrl,actual,decision):
    # Fixed strategy determines who can still be switched at D19. Avoid using
    # the next opening, future returns or eventual availability to form the group.
    live=b["q"][:,19]&~b.opp[:,1:20].any(1)
    yes=decision&live
    t=b["t"]
    freq=np.bincount(t,weights=live)
    extended=np.bincount(t,weights=yes)
    p=extended[t]/np.maximum(freq[t],1.)
    assert np.allclose(np.where(yes,ctrl["net"],ref["net"]),actual["net"],atol=1e-10)
    out=dict(selected=yes,eligible=live,prop=p)
    for k,build in [("ret",lambda a:a["net"]),("win",lambda a:(a["net"]>1.e-12).astype(float)),
                    ("loss",lambda a:(a["net"]<=-.2).astype(float)),("days",lambda a:a["days"].astype(float))]:
        y0=build(ref)
        z=build(ctrl)
        out[k]=build(actual)
        out[k+"_cash"]=y0
        out[k+"_random"]=y0+p*live*(z-y0)
        out[k+"_same"]=z
    return pd.DataFrame(out)


def main():
    tape=Tape()
    b=load_batch(1);model=More(b)
    allx=all_outcomes(1)
    baseline=allx["L20"]
    rows=[];effects=[];by_date=[]
    masks=periods(b,tape)
    keys=["keep_under_40","keep_under_60","keep_recent_high_60","keep_strong_40",
          "long_soft10_40","recover0_30","recover0_40","recover0_60","recover5_40","recover5_60","recover10_40"]
    for key in keys:
        r=CAT[key]
        ctrl=model.go(Plan("_",1,"control","",test="always",when=19,cap=r.cap,
                            guard=r.guard,level=r.level,start=r.start))
        x=allx[key]
        part=split(b,baseline,ctrl,x,model.extend[r.test])
        part["t"]=b["t"]
        part["own"]=part.ret-part.ret_random
        part["day"]=part.ret_random-part.ret_cash
        part["delta"]=part.ret-part.ret_cash
        for span,mask in masks.items():
            f=part[mask]
            g=f.groupby("t")
            mixed=g.selected.any()&(g.eligible.sum()>g.selected.sum())
            times=mixed[mixed].index
            view=f[f.t.isin(times)]
            metrics={k:f[k].mean() for k in part if k not in ["t","eligible","selected","prop"]}
            rows.append(dict(key=key,period=span,n=len(f),dates=g.ngroups,mixed=len(times),selected=int(f.selected.sum()),
                names=len(view),own_date=g.own.mean().mean(),own_mixed=view.own.mean(),
                own_mixed_dates=view.groupby("t").own.mean().mean(),
                beat_dates=(view.groupby("t").own.mean()>0).mean(),**metrics))
            if span not in ("full","old"):continue
            a=g[["ret","ret_cash","ret_random","delta","own","day","win","win_cash","loss","loss_cash"]].mean()
            a["selected"]=g.selected.sum();a["n"]=g.size()
            by_date.append(a.reset_index().assign(period=span,key=key))
            idx=b.df.loc[mask,"uid"].to_numpy()
            effects.append(pd.DataFrame(dict(period=span,key=key,uid=idx,selected=f.selected,
                           p=f.prop,increment=f.delta,random_effect=f.day,selection=f.own)))
    table=pd.DataFrame(rows)
    save(table,"random_wait")
    pd.concat(by_date,ignore_index=True).to_parquet(OUT/"wait_daily.parquet",index=False)
    pd.concat(effects,ignore_index=True).to_parquet(OUT/"wait_attribution.parquet",index=False)
    print(table.query("period=='full'")[["key","mixed","ret_cash","ret_random","ret","day","own",
                  "win_cash","win_random","win","days_random","days"]].round(5).to_string(index=False))
    print(pd.__version__)


if __name__=="__main__":main()
