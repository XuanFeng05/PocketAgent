"""Is the 30/50 line a spike? Vary two time boundaries without choosing a new winner."""
from frozen import np,pd,OUT,Tape,load_batch,save,profit
from catalogue import Plan
from fixed_comparison import periods
from follow import More
from simulate import summarize
from length_check import strategy
from decompose import substitute
from evidence import chain_ci,aggregate


def main():
    b=load_batch(1);e=More(b);tape=Tape()
    spans=periods(b,tape)
    controls={h:e.go(Plan(str(h),1,"control","",cap=h)) for h in range(20,49)}
    train=spans["early"]
    rows=[]
    for first in (26,28,30,32,34):
        for cap in (44,47,50,53,56):
            a=controls[first]
            z,eligible,on=strategy(b,e,a,first,cap)
            observed=z["days"][train].mean()
            k=min(controls,key=lambda v:abs(controls[v]["days"][train].mean()-observed))
            for period,idx in spans.items():
                v=summarize(b,z,a,idx)
                comp=controls[k]
                rows.append(dict(first=first,limit=cap,period=period,anchor=k,
                      observed=v["days"],matched=comp["days"][idx].mean(),ref=v["ref"],
                      ret=v["ret"],win=v["win"],loss20=v["loss20"],risk=v["risk"],
                      delta=v["delta"],vs20=v["ret"]-controls[20]["net"][idx].mean(),
                      vs_matched=v["ret"]-comp["net"][idx].mean(),
                      loss_delta=v["loss20"]-v["ref_loss20"],dd_delta=v["dd"]-v["ref_dd"]))
    table=pd.DataFrame(rows);save(table,"neighbors")
    out=[]
    for first,cap in ((20,60),(30,50)):
        for fees in (.001,.003,.005):
            # The fee is known before deciding if the trade is underwater.
            d=profit(1,b["c"][:,first-1],fees)
            for margin in (-.01,-.005,0,.005,.01):
                keep=(d<=margin)&b["q"][:,first-1]
                for lag in (0,1):
                    # Delay sensitivity: after reaching the line, use the following
                    # close as confirmation (must still hold), next open to execute.
                    t=profit(1,b["c"],fees)>=margin
                    t&=b["q"]
                    t[:,:first]=False
                    if lag:t&=np.roll(t,1,axis=1)
                    earlier=e.opp.copy()
                    fire=np.where(t.any(axis=1),np.argmax(t,axis=1)+1,62)
                    e.opp=np.minimum(earlier,fire)
                    extension=e.go(Plan("sensitivity",1,"control","",cap=cap))
                    e.opp=earlier
                    combined=substitute(keep,extension,controls[first])
                    for period in ("full","late","old","test"):
                        idx=spans[period]
                        r=profit(1,combined["ratio"][idx],fees)
                        base=profit(1,controls[first]["ratio"][idx],fees)
                        out.append(dict(first=first,limit=cap,period=period,fee=fees,margin=margin,
                           additional_close=lag,net=r.mean(),win=(r>1.e-12).mean(),base=base.mean(),
                           extra=(r-base).mean(),loss20=(r<=-.2).mean(),
                           days=combined["days"][idx].mean()))
    save(pd.DataFrame(out),"line_sensitivity")
    print(table.groupby("period").agg(n=("ret","size"),median_gain=("delta","median"),min_gain=("delta","min"),
          pos=("delta",lambda x:(x>0).sum()),med_timegain=("vs_matched","median"),
          vs_duration=("vs_matched",lambda x:(x>0).sum()),median_loss_change=("loss_delta","median")).round(5).to_string())


if __name__=="__main__":main()
