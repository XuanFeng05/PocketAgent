"""Is first close better than first open? Compare paired observations on the same end date."""
from core import data,np,pd,dates,SPANS,save,OUT,net_short
from uncertainty import segments
from quality import Adjustments


def main():
    m=data()
    actions=Adjustments(m)
    f=pd.read_parquet(OUT/"focal20.parquet").copy()
    f=f[f.cool].copy()
    t=f.t.to_numpy()
    s=f.s.to_numpy()
    selected=t+25<np.where(t<m.cut,m.cut,m.end)
    f=f[selected].copy()
    t=t[selected];s=s[selected]
    days=t[:,None]+np.arange(1,21)
    bars=m.bar[days,s[:,None]]
    width=np.where(m.star[s,None]|(m.gem[s,None]&(m.days[days]>="2020-08-24")),.2,.1)
    ref=bars["op"]/(1+bars["gap"])
    lo=np.floor(ref*(1-width)*100+.5000001)/100
    hi=np.floor(ref*(1+width)*100+.5000001)/100
    adj=actions(days,s[:,None])
    o=bars["o"]*adj
    c=bars["c"]*adj
    ranged=bars["h"][:,0]>bars["l"][:,0]
    # Synthetic short P&L, not a claim about inventory, auction eligibility or borrow.
    open_ok=bars["op"]>lo+1.e-7
    close_ok=bars["px"]>lo+1.e-7
    cover_ok=bars["px"][:,-1]<hi[:,-1]-1.e-7
    feasible=open_ok[:,0]&close_ok[:,0]
    normal=feasible&ranged&cover_ok
    both=normal&(bars["op"][:,0]<hi[:,0]-1e-7)&(bars["px"][:,0]<hi[:,0]-1.e-7)
    above=normal&(bars["op"][:,0]>=ref[:,0]-.0051)
    first=np.ones(len(t),dtype=bool)
    last=c[:,-1]
    rc=net_short(last/c[:,0])
    ro=net_short(last/o[:,0])
    # Unfilled attempts go to the next sellable open for up to 5 extra sessions.
    later=open_ok[:,1:6]
    next_px=np.where(later.any(axis=1),o[np.arange(len(t)),1+later.argmax(axis=1)],np.nan)
    fallbacks=np.where(open_ok[:,0],o[:,0],next_px),np.where(close_ok[:,0],c[:,0],next_px)
    oc=np.nan_to_num(net_short(last/fallbacks[0]))
    cc=np.nan_to_num(net_short(last/fallbacks[1]))
    # Opening sale and a closing sale may be adverse at different times.
    cases=dict(all=(first,ro,rc),ranged=(normal,ro,rc),common=(both,ro,rc),gap_filter=(above,ro,rc),
       attempt=(first,oc,cc),extra20=(first,oc,cc-.002*np.isfinite(fallbacks[1])),
       extra50=(first,oc,cc-.005*np.isfinite(fallbacks[1])),without2015=(m.dates.year.to_numpy()[t]!=2015,ro,rc))
    rows=[];yearly=[]
    for span in SPANS:
        left,right=dates(m,span)
        scope=(t>=left)&(t+25<right)
        for k,(allowed,r0,r1) in cases.items():
            use=scope&allowed
            a=pd.DataFrame(dict(t=t[use],open=r0[use],close=r1[use],wo=r0[use]>0,
                wc=r1[use]>0,improve=r1[use]>r0[use]+1e-12,openblock=~open_ok[use,0],
                closeblock=~close_ok[use,0],coverblock=~cover_ok[use],unres_c=~np.isfinite(fallbacks[1][use])))
            daily=a.groupby("t").mean()
            daily["delta"]=daily.close-daily.open
            avg=daily.mean().to_dict()
            years=daily.groupby(m.dates.year.to_numpy()[daily.index]).mean()
            omit=(daily.delta.sum()-daily.delta.max())/(len(daily)-1)
            best_year_removed=min(daily.loc[m.dates.year.to_numpy()[daily.index]!=yr,"delta"].mean()
                                  for yr in years.index)
            pair=np.full((right-left-25,1),np.nan)
            pair[daily.index-left,0]=daily.delta
            _,ci,_=segments(pair,120,10000)
            rows.append(dict(period=span,sample=k,n=len(a),dates=len(daily),**avg,
                 lo=ci[0,0],hi=ci[1,0],pos_years=(years.delta>0).sum(),years=len(years),
                 omit=omit,omit_year=best_year_removed,no_close=int(a.closeblock.sum()),
                 no_open=int(a.openblock.sum()),no_cover=int(a.coverblock.sum()),unknown=int(a.unres_c.sum())))
            if span in ("full","old"):
                yearly.append(years.rename_axis("year").reset_index().assign(sample=k,period=span))
    out=pd.DataFrame(rows)
    save(out,"close_test")
    save(pd.concat(yearly,ignore_index=True),"close_yearly")
    print(out.query("period=='full'")[["sample","n","open","close","wo","wc","delta","improve",
                                   "lo","hi","pos_years","omit_year","no_close","unknown"]].round(5).to_string(index=False))


if __name__=="__main__":main()
