"""Same-stock comparison with cash, hold, and entry variants. Put the interactive archive only on local disk."""
import json
import numpy as np
import pandas as pd

from study import BASE, HERE, OUT, PERIODS, lifetime_cagr


def board(symbol):
    if symbol.startswith(("300","301")):
        return "创业板"
    if symbol.startswith(("688","689")):
        return "科创板"
    return "沪市主板" if symbol.endswith(".SH") else "深市主板"


def main():
    payload={}
    groups=[]
    pairs=[]
    examples=[]
    fields=["symbol","nav","mdd","ready","quoted","anchor","exposed","orders"]
    for num,(tag,(_,end,years)) in enumerate(PERIODS.items()):
        books=pd.read_parquet(OUT/f"before_{tag}.parquet")
        books=books[(books["mode"]==0)&(books["style"]==1)]
        primary=books[books.rule=="nat_pre_both"][fields].set_index("symbol")
        prev=books[books.rule=="spring"][fields].set_index("symbol").loc[primary.index]
        source=BASE/("lifetime_stocks.parquet" if tag=="lifetime" else f"{tag}.parquet")
        hold=pd.read_parquet(source,filters=[("rule","==","hold"),("mode","==",0)]).set_index("symbol").loc[primary.index]
        budgets=pd.read_parquet(OUT/f"budget_{tag}.parquet",filters=[("rule","==","prelast"),("sizing","==","three_quarters"),("mode","==",0)]).set_index("symbol").loc[primary.index]
        inc=primary.quoted.gt(0) if tag=="lifetime" else primary.ready.eq(1)
        r=primary.loc[inc]; h=hold.loc[inc]; previous=prev.loc[inc]
        def stats(g):
            ann=lifetime_cagr(g.nav,g.anchor,end) if tag=="lifetime" else g.nav**(1/years)-1 if years else None
            return dict(n=len(g),positive=int((g.nav>1+1e-10).sum()),median=g.nav.median()-1,
                        mdd=g.mdd.median(),days=g.exposed.median(),orders=g.orders.median(),
                        dd_above15=int((g.mdd>.15).sum()),target=int(((ann>.20)&(g.mdd<=.15)).sum()) if ann is not None else None)
        for label,mask in [("all",np.ones(len(r),bool)),*[(group,r.index.map(board)==group) for group in sorted(set(r.index.map(board)))]]:
            groups.append(dict(period=tag,group=label,**stats(r[mask])))
        for label,b in [("hold",h),("original",previous)]:
            better=r.nav>b.nav+1e-10;smaller=r.mdd<b.mdd-1e-10
            pairs.append(dict(period=tag,against=label,n=len(r),higher_return=int(better.sum()),lower_drawdown=int(smaller.sum()),
                              both=int((better&smaller).sum()),both_fraction=(better&smaller).mean(),benchmark_median=b.nav.median()-1))
        if tag=="main":
            pick=["002290.SZ","688599.SH",r.nav.idxmin(),r[r.quoted==r.quoted.max()].nav.idxmin()]
            for name in dict.fromkeys(pick):
                examples.append(dict(symbol=name,quoted=int(r.at[name,"quoted"]),net=r.at[name,"nav"]-1,
                                     dd=r.at[name,"mdd"],baseline=previous.at[name,"nav"]-1,
                                     hold=h.at[name,"nav"]-1,hold_dd=h.at[name,"mdd"],orders=int(r.at[name,"orders"])))
        for name in primary.index[primary.quoted>0]:
            def fmt(x):return round(float(x),7)
            g=primary.loc[name]; v=budgets.loc[name]
            payload.setdefault(name,{})[num]=[int(g.ready),None if pd.isna(g.anchor) else g.anchor,
                *[fmt(x) for x in (g.nav-1,g.mdd,prev.at[name,"nav"]-1,prev.at[name,"mdd"],v.nav-1,v.mdd,hold.at[name,"nav"]-1,hold.at[name,"mdd"])],int(g.exposed),int(g.orders)]
    assert len(payload)==5563
    for file,data in [("per_board",groups),("paired_alternatives",pairs),("example_stocks",examples)]:
        pd.DataFrame(data).to_csv(HERE/f"{file}.csv",index=False,encoding="utf-8-sig")
    template=(HERE/"stock_review.html").read_text(encoding="utf-8")
    (OUT/"stock_comparison.html").write_text(template.replace("__ACCOUNTS__",json.dumps(payload,separators=(",",":"))),encoding="utf-8")
    print(len(payload),"stock accounts")


if __name__=="__main__":main()
