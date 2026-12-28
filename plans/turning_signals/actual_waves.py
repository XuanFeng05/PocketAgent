"""Review actual last-to-last turning points against the complete wave of that version."""
from turns import *
from pairing import load_sets,combined,bounds,PERIODS


def audit(q,pair,period,version):
    lo,hi=q.span(period)
    z,d=combined(*(q.restrict(r,period) for r in pair))
    start,end=bounds(z,d,q.T)
    last=z[end]
    same=last[:-1]//q.T==last[1:]//q.T
    inner=np.flatnonzero(same[:-1]&same[1:])+1
    rows=[]
    for k in inner:
        left=last[k-1]+1;right=last[k+1]+1
        direction=d[end[k]]
        if right%q.T>=hi or right//q.T!=left//q.T:continue
        flag=BUY if direction>0 else SELL
        opposite=SELL if direction>0 else BUY
        if not ((q.flat["flag"][left]&opposite) and (q.flat["flag"][right]&opposite)):continue
        a=q.flat[left+1:right]
        if (a["flag"]&BLOCK).any():continue
        ok=(a["flag"]&flag)>0
        if not ok.any():continue
        times=z[start[k]:end[k]+1]+1
        if not (q.flat["flag"][times[-1]]&flag):continue
        assert left<times[0]<=times[-1]<right
        fills=(q.flat["flag"][times]&flag)>0
        bp=np.argmin(np.where(ok,a["op"]*direction,np.inf))
        best=left+1+bp
        quote=q.flat["op"][best]
        gap=direction*(q.flat["op"][times]/quote-1.)
        assert (gap[fills]>=-1.e-8).all()
        close=gap<=.03+1.e-9
        hit=close&fills&(np.abs(times-best)<=3)
        done=k+1<len(same) and same[k+1]
        rows.append(dict(period=period,rule=version,side=direction,s=left//q.T,
            a=left%q.T,b=times[-1]%q.T,c=right%q.T,prev=q.flat["op"][left],
            price=q.flat["op"][times[-1]],next=q.flat["op"][right],confirmed=done,
            days=right-left,best=best%q.T,best_price=quote,delta=times[-1]-best,n=len(times),
            first_day=times[0]%q.T,too_early=best+3<times[0],too_late=best-3>times[-1],
            any_hit=hit.any(),first_hit=hit[0],last_hit=hit[-1],price_only=(close&fills).any(),
            last_price=close[-1],gap=gap[fills].min(),last_gap=gap[-1]))
    return pd.DataFrame(rows)


def main():
    q=Study();sets=load_sets(True,longer=True)
    sets["dense"]=(sets["watch"][0],sets["balanced"][1])
    stats=[];detail=[]
    for period in PERIODS:
        for name in ("original","plus","balanced","dense"):
            a=audit(q,sets[name],period,name)
            if name=="balanced":detail.append(a)
            for s in (1,-1):
                y=a[a.side==s]
                for scope,x in {"all":y,"repeat":y[y.n>1],"two":y[y.n==2],
                   "closed_repeat":y[(y.n>1)&y.confirmed],"under250":y[(y.n>1)&(y.days<=250)]}.items():
                    if x.empty:continue
                    stats.append(dict(period=period,rule=name,side=s,scope=scope,n=len(x),
                        count=int(x.any_hit.sum()),hit=x.any_hit.mean(),first=x.first_hit.mean(),
                        last=x.last_hit.mean(),price=x.price_only.mean(),end_price=x.last_price.mean(),
                        length=x.days.median(),gap=x.gap.median(),last_gap=x.last_gap.median(),
                        earlier=x.too_early.mean(),later=x.too_late.mean(),confirmed=int(x.confirmed.sum())))
        print(period,len(stats),flush=True)
    d=pd.DataFrame(stats)
    pd.concat(detail,ignore_index=True).to_parquet(OUT/"wave_details.parquet",index=False)
    save(d,"own_waves")
    print(d.query("period=='test' and rule=='balanced'").round(4).to_string(index=False))


if __name__=="__main__":main()
