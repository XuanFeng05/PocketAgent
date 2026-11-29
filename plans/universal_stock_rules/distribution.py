"""Examine nonparticipants, same-name cross-period outcomes, difficult names and achievable price ranges."""
import numpy as np
import pandas as pd
from market import HERE,OUT,loadpan,sha
from old_data import load
from pairs import CASES

def main():
    frames=[];slices=[];failure=[];bounds=[]
    for tag,(a,b,y) in CASES.items():
        names,dates,p=load() if tag=="old" else loadpan("all")
        i=dates.searchsorted(pd.Timestamp(a));e=dates.searchsorted(pd.Timestamp(b),side="right")
        base=pd.read_parquet(OUT/f"{tag}.parquet");base=base[base.rule.isin(["ma60","macd","hold","attack","rare_snap","wash_target"])]
        pair=pd.read_parquet(OUT/f"pair_{tag}.parquet");pair=pair[pair.rule.isin(["spring_post","pair_spring_post","pair_post10","pair_half"])]
        wallet=pd.read_parquet(OUT/f"wallet_{tag}.parquet");wallet=wallet[wallet.rule.isin(["spring_wallet","post10_wallet","spring_wallet_floor","post10_wallet_floor","spring_wallet_half"])]
        g=pd.concat([base,pair,wallet],ignore_index=True);g=g[g["mode"]==0].copy()
        g["period"]=tag;frames.append(g[["symbol","quoted","start_ready","period","rule","nav","mdd","buys","exposed"]])
        for (r,),q in g.groupby(["rule"]):
            active=q.buys>0
            masks={"all_archive":np.ones(len(q),bool),"any_quote":q.quoted>0,"ready_start":q.start_ready==1,"has_full_quotes":q.quoted>=(e-i)*.95,
                   "later_start":q.anchor.notna()&(q.start_ready==0),"not_warmed":q.anchor.isna()&(q.quoted>0),
                   "SH_main":q.symbol.str.match("^60")&(q.start_ready==1),"SZ_main":q.symbol.str.match("^00")&(q.start_ready==1),
                   "ChiNext":q.symbol.str.match("^30")&(q.start_ready==1),"STAR":q.symbol.str.match("^688")&(q.start_ready==1)}
            for sample,mask in masks.items():
                z=q[mask];n=len(z)
                if n==0:continue
                pos=z.nav>1+1e-10;neg=z.nav<1-1e-10;never=z.buys==0
                slices.append(dict(period=tag,rule=r,sample=sample,n=n,positive=int(pos.sum()),negative=int(neg.sum()),
                    never=int(never.sum()),flat_traded=int((~pos&~neg&~never).sum()),positive_rate=pos.mean(),good_dd15=int((pos&(z.mdd<=.15)).sum()),
                    good_dd15_rate=(pos&(z.mdd<=.15)).mean(),median=z.nav.median()-1,q10=z.nav.quantile(.1)-1,
                    median_mdd=z.mdd.median(),worst_mdd=z.mdd.max(),mean_exposure=z.exposed.mean()/(e-i)))
            if r in ("pair_spring_post","pair_post10","post10_wallet","spring_wallet_floor"):
                for flag,mask in [("all_ready",masks["ready_start"]),("regular_quotes",masks["has_full_quotes"]&masks["ready_start"])]:
                    for v in q[mask].nsmallest(3,"nav").itertuples():
                        failure.append(dict(period=tag,rule=r,scope=flag,symbol=v.symbol,return_net=v.nav-1,mdd=v.mdd,buys=v.buys,quoted=v.quoted))
        # Give the long-only strategy every advantage: perfect low buys, high sells and even
        # mark an unsold entry at the final close. This only establishes feasibility, never performance.
        lowest=np.full(len(names),np.inf);best=np.zeros(len(names));last=np.zeros(len(names));counts=np.zeros(len(names),int)
        for t in range(i,e):
            ok=p["volume"][:,t]>0;h=p["high"][:,t];l=p["low"][:,t];c=p["close"][:,t]
            best[ok]=np.maximum(best[ok],h[ok]/lowest[ok]*.999/1.001-1)
            lowest[ok]=np.minimum(lowest[ok],l[ok]);last[ok]=c[ok];counts+=ok
        can_mark=last/lowest/1.001-1
        impossible=(counts>0)&(best<=1e-12)&(can_mark<=1e-12)
        bounds.append(dict(period=tag,observed=int((counts>0).sum()),no_even_profitable_round_trip=int(((counts>0)&(best<=1e-12)).sum()),
                   no_profitable_round_or_terminal_mark=int(impossible.sum()),examples=" ".join(names[impossible][:12])))
    full=pd.concat(frames);pd.DataFrame(slices).to_csv(HERE/"coverage.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(failure).to_csv(HERE/"failures.csv",index=False,encoding="utf-8-sig");pd.DataFrame(bounds).to_csv(HERE/"feasibility.csv",index=False)
    full.to_parquet(OUT/"stock_lookup.parquet",index=False)
    x=full[full.start_ready==1];rows=[]
    for r,g in x.groupby("rule"):
        a=g.pivot(index="symbol",columns="period",values="nav")
        for cols in [["early","main"],["old","early","main"],["old","early","main","extension"]]:
            k=a[cols].dropna()
            if len(k):rows.append(dict(rule=r,periods=" + ".join(cols),n=len(k),all_profitable=int((k>1+1e-10).all(axis=1).sum()),
                    rate=(k>1+1e-10).all(axis=1).mean(),all_nonnegative=(k>=1-1e-10).all(axis=1).mean()))
    pd.DataFrame(rows).to_csv(HERE/"same_names.csv",index=False,encoding="utf-8-sig")
    wide=full[full.rule.isin(["pair_spring_post","pair_post10","post10_wallet","spring_wallet_floor"])].copy()
    wide.to_csv(OUT/"individual_stock_results.csv",index=False,encoding="utf-8-sig")
    print(pd.DataFrame(bounds).to_string(index=False))


if __name__=="__main__":main()
