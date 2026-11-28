"""Rebuild every daily cash balance/position mark from fills, plus calendar-period P&L by name."""
import sys
import numpy as np
import pandas as pd

from data import HERE,OUT,RULES,STOPS,dump,loadpan


def market_marks(pan):
    shape=pan["close"].shape
    marks=np.empty(shape,dtype=float);stale=np.empty(shape,dtype=bool)
    last=np.zeros(shape[0]);age=np.full(shape[0],10000)
    for t in range(shape[1]):
        ok=pan["volume"][:,t]>0
        last[ok]=pan["close"][ok,t];last[pan["flags"][:,t]==2]=0
        age=np.where(ok,0,age+1)
        marks[:,t]=last;stale[:,t]=age>=60
    return marks,stale


def main(peak=False):
    sy,dates,pan=loadpan("all")
    raw=np.load(OUT/"raw_open.npy",mmap_mode="r")
    sig=np.memmap(OUT/"full_signals.bin",mode="r",dtype="i1",shape=(len(dates),len(sy),6))
    lookup={s:i for i,s in enumerate(sy)};choices=pd.read_csv(HERE/"annual_choices.csv")
    meta={(r.policy,r.year):r.choice for r in choices.itertuples()}
    marks,stale=market_marks(pan)
    audit=[];contributions=[]
    stages=("peak_early","peak_main","peak_newrank_early","peak_newrank_main") if peak else ("early","main","continuous","meta","meta_main")
    for stage in stages:
        logs=pd.read_csv(OUT/f"{stage}_fills.csv");curves=pd.read_csv(OUT/f"{stage}_curve.csv")
        logs["j"]=logs.symbol.map(lookup)
        logs["t"]=dates.get_indexer(pd.to_datetime(logs.date))
        logs["value"]=logs.price*logs.units
        loggroups={k:g for k,g in logs.groupby("policy",sort=False)}
        worst=0.;points=0;lots_buys=0;orders=0
        for key,curve in curves.groupby("policy",sort=False):
            ts=dates.get_indexer(pd.to_datetime(curve.date));first,last=ts[0],ts[-1];N=len(ts)
            assert np.all(np.diff(ts)==1)
            log=loggroups.get(key,logs.iloc[:0]);lots=key.endswith("_lots");restricted=lots or key.endswith("_stress")
            cash_change=np.zeros(N);invested=np.zeros(N);pos_change=np.zeros(N,dtype=int)
            buy=log[log.side=="B"].copy();sell=log[log.side=="S"].copy()
            for part,direction in [(buy,-1),(sell,1)]:
                np.add.at(cash_change,part.t.to_numpy(dtype=int)-first,direction*part.value-part.fee)
                np.add.at(pos_change,part.t.to_numpy(dtype=int)-first,-direction)
            cash=1e5+cash_change.cumsum()
            np.testing.assert_array_equal(pos_change.cumsum(),curve.positions.to_numpy())
            if len(buy):
                if key in ("strict","highest"):
                    buy["rule"]=[RULES.index(meta[(key,int(day[:4]))].split("/")[0]) for day in buy.date]
                    rate=.001
                else:
                    rule,sel,overlay,mode=key.split("/");buy["rule"]=RULES.index(rule);rate=int(mode.split("_")[0])/1e4
                orders+=len(log);points+=N
                expected_charge=np.minimum(log.value,np.maximum(5. if lots else 0.,rate*log.value))
                np.testing.assert_allclose(log.fee,expected_charge,rtol=1e-10,atol=1e-8)
                bi=buy.t.to_numpy(dtype=int);bj=buy.j.to_numpy(dtype=int)
                assert np.all(sig[bi-1,bj,buy.rule.to_numpy(dtype=int)]==1)
                np.testing.assert_allclose(buy.price,pan["open"][bj,bi],rtol=1e-12)
                if lots:
                    sizes=buy.value.to_numpy()/raw[bj,bi]
                    np.testing.assert_allclose(sizes/100,np.round(sizes/100),rtol=0,atol=1e-7)
                    assert np.all(sizes+1e-7>=np.where(np.char.startswith(np.array(sy[bj],dtype=str),"688"),200,100))
                    lots_buys+=len(buy)
                buy["seq"]=buy.groupby("j").cumcount();sell["seq"]=sell.groupby("j").cumcount()
                merged=buy.merge(sell[["j","seq","t","price","units","fee","reason","pnl"]],on=["j","seq"],how="left",suffixes=("","_s"),validate="one_to_one")
                exited=merged.dropna(subset=["t_s"])
                assert len(exited)==len(sell) and (exited.t_s>exited.t).all()
                np.testing.assert_allclose(exited.units,exited.units_s,rtol=1e-12)
                si=exited.t_s.to_numpy(dtype=int);sj=exited.j.to_numpy(dtype=int)
                stop=exited.price.to_numpy()*(1-STOPS[exited.rule.to_numpy(dtype=int)])
                expected_exit=np.where(exited.reason_s=="writeoff",0,np.where(exited.reason_s=="intraday",stop,pan["open"][sj,si]))
                np.testing.assert_allclose(exited.price_s,expected_exit,rtol=1e-12,atol=1e-12)
                np.testing.assert_allclose(exited.pnl_s,exited.units*(exited.price_s-exited.price)-exited.fee-exited.fee_s,rtol=1e-9,atol=1e-7)
                end_attr=dates.searchsorted("2025-12-31",side="right")-1 if stage in ("main","meta_main") else last
                by_name={};realized=0.;open_pnl=0.
                for r in merged.itertuples(index=False):
                    b=r.t;end=int(r.t_s) if pd.notna(r.t_s) else last+1
                    prices=marks[r.j,b:end]
                    if restricted:prices=np.where(stale[r.j,b:end],0.,prices)
                    invested[b-first:end-first]+=r.units*prices
                    if b>end_attr:continue
                    if end<=end_attr:
                        change=r.pnl_s;realized+=change
                    else:
                        price=0 if restricted and stale[r.j,end_attr] else marks[r.j,end_attr]
                        change=r.units*price-r.value-r.fee;open_pnl+=change
                    by_name[r.symbol]=by_name.get(r.symbol,0.)+change
                if stage in ("early","main","meta","meta_main"):
                    expectation=curve.nav.iloc[end_attr-first]-1e5
                    assert abs(realized+open_pnl-expectation)<1e-5
                    ranked=sorted(by_name.items(),key=lambda kv:-kv[1])
                    contributions.append(dict(run=stage,policy=key,names=len(by_name),
                        realized=realized/1e5,open_pnl=open_pnl/1e5,largest_name=ranked[0][0],
                        top1=ranked[0][1]/1e5,top3=sum(x[1] for x in ranked[:3])/1e5,
                        ex_top_3=(expectation-sum(x[1] for x in ranked[:3]))/1e5))
            err=max(np.abs(cash-curve.cash).max(),np.abs(cash+invested-curve.nav).max());worst=max(worst,err)
            assert err<1e-4,(stage,key,err)
        audit.append(dict(run=stage,policies=curves.policy.nunique(),nav_checks=len(curves),fill_checks=len(logs),
                          board_lot_buys=lots_buys,max_absolute_rmb_error=worst))
        print(audit[-1],flush=True)
    dump(OUT/("peak_ledger_audit.json" if peak else "ledger_audit.json"),audit)
    if not peak:
        pd.DataFrame(contributions).to_csv(HERE/"concentration.csv",index=False,encoding="utf-8-sig")


if __name__=="__main__":main("--peak" in sys.argv)
