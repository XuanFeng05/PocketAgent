"""Fixed shadow-trade permission on the same symbol, including foregone profitable trades."""
import numpy as np
import pandas as pd
from market import OUT,HERE
from old_data import load

def permission(buys,closed,scope,cold):
    closed=closed.sort_values(["exit","leg","buy"]);x=closed.exit.to_numpy();ret=closed.gross_factor.to_numpy()
    ix=x.searchsorted(buys,side="left");out=np.full(len(buys),not cold)
    enough=ix>=4
    previous=ret[ix[enough,None]-np.arange(1,5)]
    out[enough]=(np.sum(previous>1+1e-12,axis=1)>=2)&(np.prod(previous,axis=1)>1+1e-12)
    return out


def main():
    sy,dates,p=load(OUT/"lifetime");logs=pd.read_csv(OUT/"life_pair_trades.csv")
    logs=logs[logs.leg.isin(["post10","wash_target"])].copy();logs["buy"]=dates.get_indexer(pd.to_datetime(logs.buy));logs["exit"]=dates.get_indexer(pd.to_datetime(logs.exit))
    methods=["base","all_warm","all_cold","leg_warm","leg_cold"]
    spans={"reserved":("1997","2003-12-31",7),"old":("2004","2013-12-31",10),"early":("2014","2021-12-31",8),
           "main":("2022","2025-12-31",4),"extension":("2026","2026-11-27",None),"lifetime":("1997","2026-11-27",None)}
    where={k:(dates.searchsorted(pd.Timestamp(a)),dates.searchsorted(pd.Timestamp(b),side="right")) for k,(a,b,y) in spans.items()}
    records=[];groups={s:g for s,g in logs.groupby("symbol")}
    control=pd.read_parquet(OUT/"lifetime_stocks.parquet").query("rule=='pair_post10' and mode==0").set_index("symbol")
    err=0.
    for j,s in enumerate(sy):
        ok=p["volume"][j]>0;obs=np.flatnonzero(ok);g=groups.get(s,logs.iloc[:0]).copy().sort_values(["buy","leg"])
        closed=g[g.status=="closed"]
        g["base"]=True
        for warm in (True,False):
            g["all_"+("warm" if warm else "cold")]=permission(g.buy.to_numpy(),closed,"all",not warm)
            k="leg_"+("warm" if warm else "cold");g[k]=False
            for leg,ls in g.groupby("leg"):
                g.loc[ls.index,k]=permission(ls.buy.to_numpy(),closed[closed.leg==leg],"leg",not warm)
        mark=pd.Series(p["close"][j]).where(ok).mask(p["flags"][j]==2,0.).ffill().fillna(0.).to_numpy()
        for tag,(lo,hi) in where.items():
            start_ready=len(obs)>=100 and ok[lo] and obs[99]<=lo
            ix=obs[(obs>=lo)&(obs<hi)&(obs>=obs[99] if len(obs)>=100 else False)]
            anchor=ix[0] if len(ix) else hi
            trades=g[(g.buy>anchor)&(g.buy<hi)]
            for m in methods:
                cashflow=np.zeros(hi-lo);held=np.zeros(hi-lo);cashflow[0]=1.;wallet={"post10":.5,"wash_target":.5}
                accepted=trades[trades[m].eq(True)]
                for r in accepted.itertuples():
                    b=r.buy;e=min(r.exit,hi);cash=wallet[r.leg];units=cash/(p["open"][j,b]*1.001)
                    cashflow[b-lo]-=cash
                    if r.status=="open":e=hi
                    held[b-lo:e-lo]+=units*mark[b:e]
                    if r.status=="closed" and r.exit<hi:
                        wallet[r.leg]=cash*r.gross_factor;cashflow[r.exit-lo]+=wallet[r.leg]
                nav=cashflow.cumsum()+held;peak=np.maximum.accumulate(nav).clip(min=1.)
                mdd=max(1-nav/peak)
                records.append((s,tag,m,int(start_ready),int(ok[lo:hi].any()),len(accepted),nav[-1],mdd))
                if tag=="lifetime" and m=="base":err=max(err,abs(nav[-1]-control.at[s,"nav"]),abs(mdd-control.at[s,"mdd"]))
    assert err<1e-8,err
    d=pd.DataFrame(records,columns=["symbol","period","method","start_ready","observed","buys","nav","mdd"])
    d.to_parquet(OUT/"history_filters.parquet",index=False);result=[]
    for (period,method),r in d.groupby(["period","method"]):
        for sample,z in [("observed",r[r.observed==1]),("inception",r[r.start_ready==1])]:
            w=z.nav.gt(1+1e-10);q=z.nav.lt(1-1e-10)
            result.append(dict(period=period,method=method,sample=sample,n=len(z),positive=int(w.sum()),negative=int(q.sum()),
                never=int((z.buys==0).sum()),positive_rate=w.mean(),median=z.nav.median()-1,q10=z.nav.quantile(.1)-1,
                median_mdd=z.mdd.median(),worst=z.nav.min()-1,median_buys=z.buys.median()))
    x=pd.DataFrame(result);x.to_csv(HERE/"self_history.csv",index=False,encoding="utf-8-sig")
    print("lifetime independent tape error",err);print(x.query("period=='main' and sample=='inception'").round(4).to_string(index=False))

if __name__=="__main__":main()
