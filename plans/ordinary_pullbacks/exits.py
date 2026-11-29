"""Replay the same entry dates with feasible take-profits and clearly labelled hindsight ceilings."""
import numpy as np
import pandas as pd

from research import BASE,HERE,OUT,PERIODS,lifetime_cagr
from old_data import load,HIST
from study import loadpan


def alternative_exits(e,sy,ds,p,at_close):
    start=ds.get_indexer(e.entry);end=ds.get_indexer(e.exit);ids=pd.Index(sy).get_indexer(e.symbol)
    assert min(start.min(),end.min(),ids.min())>=0
    o=p["open"];cl=p["close"];vol=p["volume"];high=p["high"]
    n=len(e);entry=o[ids,start];closed=e.closed.to_numpy()==1;real=1+e.net.to_numpy()
    assert (end>=start).all() and (entry>0).all()
    best=real.copy();cashval=np.ones((3,n));lo=cashval.copy();hi=cashval.copy()
    dd=np.zeros_like(cashval);finished=np.zeros_like(cashval,dtype=bool)
    fee=.001;adjusted=entry*(1+fee)
    lasts=np.full(n,np.nan)
    for delta in range(1+max(end-start)):
        ix=np.flatnonzero(start+delta<=end)
        k=start[ix]+delta;j=ids[ix];v=vol[j,k]>0
        price_open=o[j,k];price_high=high[j,k];quote=cl[j,k]
        lasts[ix]=np.where(v,quote,lasts[ix])
        cutoff=end[ix]==k
        open_only=cutoff & closed[ix] & (not at_close)
        can_sell=v & (delta>=1)
        best_price=np.where(open_only,price_open,price_high)
        use=ix[can_sell]
        best[use]=np.maximum(best[use],best_price[can_sell]*(1-fee)/adjusted[use])
        for policy,target in enumerate((None,.02,.04)):
            active=~finished[policy,ix]
            value=np.where(cutoff,real[ix],lasts[ix]/adjusted[ix])
            resolved=cutoff.copy()
            if target:
                limit=entry[ix]*(1+target)
                gap=price_open>=limit
                crosses=can_sell & (gap | (~open_only & (price_high>limit*(1+1e-10))))
                value=np.where(crosses,np.where(gap,price_open,limit)*(1-fee)/adjusted[ix],value)
                resolved|=crosses
            who=ix[active];val=value[active]
            assert np.isfinite(val).all()
            cashval[policy,who]=val
            hi[policy,who]=np.maximum(hi[policy,who],val)
            lo[policy,who]=np.minimum(lo[policy,who],val)
            dd[policy,who]=np.maximum(dd[policy,who],1-val/hi[policy,who])
            finished[policy,ix[resolved]]=True
    np.testing.assert_allclose(real,cashval[0],rtol=1e-11,atol=1e-12)
    assert finished.all()
    return cashval,hi,lo,dd,best


def path_stats(e,factors,universe,local=None):
    rows=pd.DataFrame({"symbol":e.symbol,"factor":factors})
    seq=rows.groupby("symbol",sort=False).factor.cumprod()
    before=seq.groupby(rows.symbol,sort=False).shift().fillna(1.)
    last=seq.groupby(rows.symbol,sort=False).last().reindex(universe,fill_value=1.)
    if local is None:return last,None
    high,low,intra=local
    peak=(before*high).groupby(rows.symbol,sort=False).cummax()
    prior=peak.groupby(rows.symbol,sort=False).shift().fillna(1.)
    dd=np.maximum(intra,1-before*low/prior).groupby(rows.symbol).max().reindex(universe,fill_value=0.)
    return last,dd


def main():
    rows=[];audit=[];cases=[]
    for tag,(a,b,years) in PERIODS.items():
        sy,ds,p=(load(BASE/tag) if tag in ("reserved","lifetime") else load(HIST) if tag=="old" else loadpan("all"))
        for kind,filename,rule in [("pull","events","turn5"),("auction","auction_trades","auction2_close")]:
            prefix="auction_" if kind=="auction" else ""
            ref=pd.read_parquet(OUT/f"{prefix}{tag}.parquet",filters=[("rule","==",rule),("account","==","alone"),("mode","==",0)]).set_index("symbol").loc[sy]
            e=pd.read_csv(OUT/f"{filename}_{tag}.csv",parse_dates=["entry","exit"]).sort_values(["symbol","entry"]).reset_index(drop=True)
            counts=e.groupby("symbol").size().reindex(sy,fill_value=0)
            np.testing.assert_array_equal(counts,ref.buys)
            cash,hi,lo,dd,best=alternative_exits(e,sy,ds,p,kind=="auction")
            factors=[*cash,np.maximum(1.,cash[0]),best,np.maximum(1.,best)]
            for idx,(label,factor) in enumerate(zip(["fixed","take2","take4","oracle_buy","oracle_sell","oracle_both"],factors)):
                v,draw=path_stats(e,factor,sy,(hi[idx],lo[idx],dd[idx]) if idx<3 else None)
                if idx==0:
                    error=max((v-ref.nav).abs().max(),(draw-ref.mdd).abs().max())
                    assert error<1e-8,(tag,kind,error)
                    audit.append(float(error))
                mask=(ref.quoted>0) if tag=="lifetime" else (ref.ready==1)
                z=v[mask];use=draw[mask] if draw is not None else None
                ann=lifetime_cagr(z,ref.loc[z.index,"anchor"],b) if tag=="lifetime" else (z**(1/years)-1 if years else None)
                rows.append(dict(period=tag,kind=kind,variant=label,n=len(z),no_trades=int(ref.loc[z.index,"buys"].eq(0).sum()),
                                 positive=int((z>1+1e-10).sum()),median=z.median()-1,
                                 median_cagr=ann.median() if ann is not None else None,
                                 annualized=int(ann.notna().sum()) if ann is not None else None,
                                 annual20=int((ann>.2).sum()) if ann is not None else None,
                                 median_mdd=use.median() if use is not None else None,
                                 joint=int(((ann>.20)&(use<=.15)).sum()) if use is not None and ann is not None else None))
                if tag=="main":
                    for s in ("002290.SZ","688599.SH","000001.SZ"):
                        cases.append(dict(symbol=s,kind=kind,variant=label,buys=int(ref.at[s,"buys"]),net=v[s]-1,dd=draw[s] if draw is not None else None))
    pd.DataFrame(rows).to_csv(HERE/"exit_comparison.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(cases).to_csv(HERE/"exit_cases.csv",index=False,encoding="utf-8-sig")
    from study import dump
    dump(HERE/"exit_checks.json",dict(complete_periods_and_methods=len(audit),maximum_nav_or_mdd_error=max(audit)))
    print("Reconstructed all standalone accounts and daily drawdowns in",len(audit),"stock/period panels.")


if __name__=="__main__":main()
