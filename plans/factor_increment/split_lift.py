"""Exact accounting: changes in means due to date weights versus selection within dates."""
from concentration import *
from efi_stats import hac


def attribution(t,y,mask,ref,cal):
    avg=np.zeros(len(cal))
    np.divide(np.bincount(t,weights=y,minlength=len(cal)),np.bincount(t,minlength=len(cal)),
               out=avg,where=np.bincount(t,minlength=len(cal))>0)
    return anchored(t,y,mask,ref,avg[t])


def anchored(t,y,new,base,bar):
    # Any newly admitted trade can occur on a date with no baseline entry.
    # The common reference is the mean across all same-direction, priceable opportunities.
    raw=y[new].mean()-y[base].mean()
    calendar=bar[new].mean()-bar[base].mean()
    within=(y[new]-bar[new]).mean()-(y[base]-bar[base]).mean()
    assert abs(raw-calendar-within)<1e-10
    return raw,calendar,within


def task(q,x,book,labels,v):
    rules=lock()
    legs,selected=causal_active(q,x,v,"test")
    output=[]
    for s in SIDES:
        for group in ("live","event20","event60"):
            if group=="live":
                ok=(legs.side.to_numpy()==s)&np.isfinite(legs.net.to_numpy())
                t=legs.signal.to_numpy()[ok]
                y=legs.net.to_numpy()[ok]
                ids=legs.id.to_numpy()[ok]
                base=selected[0,ok]
            else:
                h=int(group[5:])
                net=book["net"+str(h)].to_numpy()
                ids=np.flatnonzero(era(x,q,"test",h)&(x.d==s)&np.isfinite(net))
                t=x.t[ids];y=net[ids];base=np.ones(len(t),bool)
            mu=day_mean(t,y,q.T)[t]
            up=(y>1.e-12).astype(float);rate=day_mean(t,up,q.T)[t]
            for j,a in enumerate(rules,1):
                if a.side!=s or a.keep<0:continue
                new=selected[j,ok] if group=="live" else v[a.id,ids]!=1-a.keep
                if not new.any():continue
                net,timing,stock=anchored(t,y,new,base,mu)
                win,at_dates,at_stocks=anchored(t,up,new,base,rate)
                output.append(dict(side=s,key=a.key,group=group,n=new.sum(),diff=net,dates=timing,within=stock,
                              win=win,win_dates=at_dates,win_within=at_stocks))
    d=pd.DataFrame(output)
    save(d,"decompose")
    compare=d.query("group=='live'").merge(read("replays").query("period=='test'"),on=["side","key"])
    np.testing.assert_allclose(compare["diff"],compare.lift_net,atol=1.e-12)
    print(d.query("group=='live' and ((side==1 and key in ['menu_buy_broad','market_down','prior_082','prior_051','prior_030']) or (side==-1 and key in ['jump1','prior_093','pulse_fast','menu_sell_v_rsi']))").round(5).to_string(index=False))


if __name__=="__main__":
    q,x=inputs()
    task(q,x,pd.read_parquet(OUT/"alerts.parquet"),*features())
