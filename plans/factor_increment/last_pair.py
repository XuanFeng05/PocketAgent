"""Separate look-back view only. Never passed to preselection, original scores or the live ledger."""
from increment_data import *
from event_study import lock


def last_nodes(q,x,inside,end,inc):
    loc=np.flatnonzero(inside)
    i,j=bounds(x.z[loc],x.d[loc],q.T)
    index=loc[j]
    z=x.z[index];sign=x.d[index]
    ok=(z%q.T+1<end)
    at=np.minimum(z+1,len(q.flat)-1)
    ok&=(q.flat["flag"][at]&np.where(sign==1,BUY,SELL))!=0
    same=(z[:-1]//q.T)==(z[1:]//q.T)
    a=np.flatnonzero(same);b=a+1
    valid=ok[a]&ok[b]&(inc[at[a]]==inc[at[b]])
    known=np.r_[same,False][b]
    ratio=q.flat["op"][at[b[valid]]]/q.flat["op"][at[a[valid]]]
    directions=sign[a[valid]]
    days=z[b[valid]]-z[a[valid]]
    net=np.where(directions==1,ratio*.999/1.001-1,.999-ratio*1.001)
    return directions,days,net,known[valid],sign[a]


def run():
    q,x=inputs();labels,v=features();rules=lock()
    barrier=isolated(q);rows=[]
    for period in ["test","full"]:
        eligible=era(x,q,period);hi=q.span(period)[1]
        for r in [None]+[a for a in rules if a.keep>=0]:
            selected=eligible if r is None else eligible&((x.d!=r.side)|(v[r.id]!=1-r.keep))
            sign,days,net,known,all_seen=last_nodes(q,x,selected,hi,barrier)
            for side in SIDES:
                for mode,subset in [("all",sign==side),("confirmed",(sign==side)&known)]:
                    record=dict(period=period,key=r.key if r else "baseline",applied=r.side if r else 0,
                          side=side,scope=mode,n=int(subset.sum()),total=int((all_seen==side).sum()),
                          unmatched=int((all_seen==side).sum()-(sign==side).sum()))
                    if subset.any():
                        record.update(net=net[subset].mean(),win=(net[subset]>1.e-12).mean(),
                                  median=np.median(net[subset]),med_days=np.median(days[subset]))
                    rows.append(record)
        print(period,len(rows),flush=True)
    d=pd.DataFrame(rows)
    save(d,"last_turns")
    original=pd.read_csv(TURNS/"pair_summary.csv",encoding="utf-8-sig").query("kind=='last' and rule=='balanced'")
    w=d[d.key=="baseline"].merge(original,on=["side","period","scope"])
    assert len(w)==8
    assert (w.n_x==w.n_y).all()
    np.testing.assert_allclose(w.net,w.ret,rtol=0,atol=1.e-11)
    print("verified prior shared endpoints",flush=True)


if __name__=="__main__":run()
