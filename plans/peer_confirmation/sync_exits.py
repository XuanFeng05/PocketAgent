"""Test real exits on the identical synchronized-momentum entries; enforce next-day sale eligibility."""
import numpy as np
import pandas as pd
from peer_data import HERE,OUT,BASE,PERIODS,load,dump
from study import loadpan,lifetime_cagr
from old_data import HIST
from exits import path_stats

SALES=[("fixed",0,0,0,0,0),("second_open",2,0,0,0,0),("fifth_open",5,0,0,0,0),
       ("take3",0,.03,0,0,0),("take6",0,.06,0,0,0),("take10",0,.10,0,0,0),
       ("tp6_stop5",0,.06,.05,0,0),("tp10_stop8",0,.10,.08,0,0),
       ("trail6",0,0,0,.06,.04),("trail6_stop",0,0,.08,.06,.04),
       ("trail10",0,0,0,.10,.06),("trail10_stop",0,0,.08,.10,.06)]


def replay(e,sy,ds,p):
    first=ds.get_indexer(e.entry);end=ds.get_indexer(e.exit);j=pd.Index(sy).get_indexer(e.symbol)
    assert min(j.min(),first.min(),end.min())>=0
    n=len(e);entry=p["open"][j,first];fee=.001;fund=entry*(1+fee)
    assert (entry>0).all()
    val=np.ones((len(SALES),n));lo=val.copy();hi=val.copy();dd=np.zeros_like(val);closed=np.zeros_like(val,bool)
    high_hist=entry.copy();mark=entry.copy();age=np.zeros(n,int)
    best=np.full(n,-1.);best_age=np.full(n,-1,int)
    realized=e.net.to_numpy()+1;executed=e.closed.to_numpy()==1
    force=np.zeros_like(val,bool)
    for delta in range(max(end-first)+1):
        ix=np.flatnonzero(first+delta<=end);t=first[ix]+delta;sym=j[ix]
        valid=p["volume"][sym,t]>0;o=p["open"][sym,t];h=p["high"][sym,t];l=p["low"][sym,t];c=p["close"][sym,t]
        eligible=(delta>0)&valid;arrival=t==end[ix];only_open=arrival & executed[ix]
        age[ix]+=valid
        mark[ix]=np.where(valid,c,mark[ix])
        best_px=np.where(only_open,o,h);improve=eligible&(best_px*(1-fee)/fund[ix]-1>best[ix])
        best[ix[improve]]=best_px[improve]*(1-fee)/fund[ix[improve]]-1;best_age[ix[improve]]=age[ix[improve]]
        for k,(_,time,profit,loss,arm,trail) in enumerate(SALES):
            active=~closed[k,ix]
            who=ix[active]
            if not len(who):continue
            fills=np.full(len(ix),np.nan)
            if time:fills=np.where(eligible&(age[ix]>=time),o,np.nan)
            if profit or loss or arm:
                tp=entry[ix]*(1+profit) if profit else np.full(len(ix),np.inf)
                stop=entry[ix]*(1-loss) if loss else np.full(len(ix),-np.inf)
                if arm:
                    live=high_hist[ix]>=entry[ix]*(1+arm)
                    stop=np.where(live,np.maximum(entry[ix],high_hist[ix]*(1-trail)),stop)
                gap=force[k,ix]|(o<=stop)|(o>=tp)
                hit_stop=~only_open&(l<=stop)
                hit_profit=~only_open&(h>tp*(1+1e-10))
                fills=np.where(eligible & (gap|hit_stop|hit_profit),np.where(gap,o,np.where(hit_stop,stop,tp)),np.nan)
                if delta==0 and loss:
                    force[k,ix]=valid&(l<=entry[ix]*(1-loss))
            filled=np.isfinite(fills);done=arrival|filled
            end_value=np.where(filled,fills*(1-fee)/fund[ix],np.where(arrival,realized[ix],mark[ix]/fund[ix]))
            value=end_value[active]
            val[k,who]=value;hi[k,who]=np.maximum(hi[k,who],value);lo[k,who]=np.minimum(lo[k,who],value)
            dd[k,who]=np.maximum(dd[k,who],1-value/hi[k,who]);closed[k,ix[done]]=True
        high_hist[ix]=np.where(valid,np.maximum(high_hist[ix],h),high_hist[ix])
    np.testing.assert_allclose(np.maximum(realized-1,best),e.best,atol=1e-10,rtol=1e-10)
    assert closed.all()
    return val,lo,hi,dd,best,best_age


def main():
    rows=[];peaks=[];examples=[];errors=[];distribution=[]
    for tag,(_,b,yrs) in PERIODS.items():
        sy,ds,p=load(BASE/tag) if tag in ("reserved","lifetime") else load(HIST) if tag=="old" else loadpan("all")
        log=pd.read_csv(OUT/f"trades_{tag}.csv",parse_dates=["entry","exit"])
        e=log[log.rule=="sync"].sort_values(["symbol","entry"]).reset_index(drop=True)
        ref=pd.read_parquet(OUT/f"{tag}.parquet",filters=[("rule","==","sync"),("account","==","alone"),("mode","==",0)]).set_index("symbol").loc[sy]
        eligible=ref.quoted.gt(0) if tag=="lifetime" else ref.ready.eq(1)
        val,lo,hi,dd,best,age=replay(e,sy,ds,p)
        subset=e.symbol.isin(ref[eligible].index).to_numpy();sel=subset&(age>0)&(best>0)
        peaks.append(dict(period=tag,trades=int(subset.sum()),positive_peak=int(sel.sum()),peak_day_median=np.median(age[sel]),
                     peak_by_fifth=(age[sel]<=5).mean(),peak_late=(age[sel]>=15).mean(),peak_reaches6=(best[subset]>=.06).mean(),
                     peak_reaches10=(best[subset]>=.10).mean(),actual_net_median=e.net[subset].median(),best_median=e.best[subset].median()))
        for k,(label,*_) in enumerate(SALES):
            net=val[k,subset&(e.closed.to_numpy()==1)]-1
            distribution.append(dict(period=tag,rule=label,closed=len(net),win_rate=(net>0).mean(),
                mean=net.mean(),median=np.median(net),average_win=net[net>0].mean(),average_loss=net[net<0].mean()))
            nav,draw=path_stats(e,val[k],sy,(hi[k],lo[k],dd[k]))
            if k==0:
                err=max(abs(nav-ref.nav).max(),abs(draw-ref.mdd).max());assert err<1e-8;errors.append(float(err))
            z=nav[eligible];dr=draw[eligible]
            ann=lifetime_cagr(z,ref.loc[z.index,"anchor"],b) if tag=="lifetime" else z**(1/yrs)-1 if yrs else None
            rows.append(dict(period=tag,rule=label,n=len(z),positive_rate=z.gt(1+1e-10).mean(),median=z.median()-1,
                             median_cagr=ann.median() if ann is not None else None,median_mdd=dr.median(),
                             above20=int(ann.gt(.20).sum()) if ann is not None else None,
                             joint=int((ann.gt(.20)&dr.le(.15)).sum()) if ann is not None else None,
                             beats_fixed=int(z.gt(ref.loc[z.index,"nav"]+1e-10).sum())))
            if tag=="main":
                name="002290.SZ"
                examples.append(dict(symbol=name,rule=label,net=nav[name]-1,mdd=draw[name],buys=int(ref.at[name,"buys"])))
        print(tag,len(e),flush=True)
    for name,records in [("sync_exits",rows),("sync_peaks",peaks),("sync_example",examples),("sync_trade_distribution",distribution)]:
        pd.DataFrame(records).to_csv(HERE/f"{name}.csv",index=False,encoding="utf-8-sig")
    dump(HERE/"sync_checks.json",dict(complete_panels=len(errors),max_account_error=max(errors)))


if __name__=="__main__":main()
