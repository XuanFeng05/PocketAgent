"""Independent decision replay: test which stocks are chosen, order size, exits and daily NAV."""
import sys
import numpy as np
import pandas as pd

from data import HERE,OUT,RULES,STOPS,dump,loadpan
from formation import schedules
from ledger import market_marks


def main(peak=False):
    sy,dates,p=loadpan("all");rank=schedules(sy)
    sig=np.memmap(OUT/"full_signals.bin",dtype="i1",mode="r",shape=(len(dates),len(sy),6))
    tape=pd.read_csv(OUT/"sessions.txt",sep=" ",header=None,names=["date","q","gate","week"])
    raw=np.load(OUT/"raw_open.npy",mmap_mode="r")
    mark,stale=market_marks(p)
    prefix="peak_main" if peak else "main"
    curves=pd.read_csv(OUT/f"{prefix}_curve.csv");logs=pd.read_csv(OUT/f"{prefix}_fills.csv")
    plans=["long_ma/efficiency/plain/10","dual_ma/low_vol/risk/10","macd/low_vol/plain/10","short_ma/low_vol/combined/10",
           "boll/efficiency/combined/10_lots","kdj/past_rule/plain/20","dual_ma/past_rule/combined/10_stress",
           "long_ma/random_8/plain/10","macd/pool/plain/10_stress","short_ma/low_vol/weekly/10","kdj/efficiency/gate/10",
           "long_ma/low_vol/plain/10_lots","macd/past_rule/plain/0","dual_ma/low_vol/combined/10_lots"]
    evidence=[]
    for name in plans:
        rule,sel,overlay,mode=name.split("/");r=RULES.index(rule)
        rate=int(mode.split("_")[0])/10000.;lots=mode.endswith("lots");stress=mode.endswith(("stress","lots"))
        cost=lambda notional:min(notional,max(5. if lots else 0.,rate*notional))
        held={};cash=100000.;week=None;maxerr=0.;expected=[]
        curve=curves[curves.policy==name]
        for row in curve.itertuples():
            i=dates.get_loc(row.date);day=tape.iloc[i]
            op=p["open"][:,i];vol=p["volume"][:,i];prior=mark[:,i-1];low=p["low"][:,i]
            valid=vol>0
            flat=(np.abs(p["high"][:,i]-low)<1e-9)&(prior>0)
            upper=stress&flat&(op>prior*1.047);lower=stress&flat&(op<prior*.953)
            opening={j:op[j] if valid[j] else (0. if p["flags"][j,i]==2 or (stress and stale[j,i]) else prior[j]) for j in held}
            budget_nav=cash+sum(h["u"]*opening[j] for j,h in held.items());sells=set()
            def exit_trade(j,px,reason):
                nonlocal cash
                h=held.pop(j);v=px*h["u"];cash+=v-cost(v)
                expected.append((row.date,sy[j],"S",px,h["u"],reason));sells.add(j)
            for j in reversed(list(held)):
                h=held[j]
                if p["flags"][j,i]==2:exit_trade(j,0.,"writeoff");continue
                if not valid[j]:continue
                gap=not peak and STOPS[r]>0 and op[j]<=h["stop"]
                if h["forced"] or h["exit"] or gap:
                    if not lower[j]:
                        exit_trade(j,op[j],"pending" if h["forced"] else "gap" if gap else "signal")
                    elif gap:h["forced"]=True
            available=5-len(held)
            if overlay in ("weekly","combined"):available=min(available,int(week!=day.week))
            if overlay in ("gate","combined") and not day.gate:available=0
            ids=rank[day.q][r][sel]
            orders=[int(j) for j in ids[sig[i-1,ids,r]>0] if j not in held and j not in sells][:available]
            for j in orders:
                if not valid[j] or upper[j]:continue
                w=.2
                if overlay in ("risk","combined"):
                    if STOPS[r]:risk=STOPS[r]
                    else:
                        ix=np.flatnonzero(p["volume"][j,:i]>0)[-15:]
                        pc=p["close"][j,ix[:-1]]
                        true=np.maximum(p["high"][j,ix[1:]]-p["low"][j,ix[1:]],np.maximum(
                                        abs(p["high"][j,ix[1:]]-pc),abs(p["low"][j,ix[1:]]-pc)))
                        risk=2*true.mean()/p["close"][j,ix[-1]]
                    if risk>0:w=min(.2,.005/risk)
                money=min(cash,budget_nav*w);notional=money/(1+rate)
                if lots:
                    one=raw[j,i]*100;count=int(notional//one)
                    while count>0 and count*one+cost(count*one)>money+1e-8:count-=1
                    if count < (2 if sy[j].startswith("688") else 1):continue
                    notional=count*one
                if notional<1e-8:continue
                u=notional/op[j];cash-=notional+cost(notional);week=day.week
                held[j]=dict(u=u,date=i,stop=op[j]*(1-STOPS[r]),top=op[j],forced=False,exit=False)
                expected.append((row.date,sy[j],"B",op[j],u,"signal"))
            for j in reversed(list(held)):
                if not valid[j]:continue
                h=held[j]
                if peak and STOPS[r]:
                    h["top"]=max(h["top"],mark[j,i])
                    if mark[j,i]<=h["top"]*(1-STOPS[r]):h["forced"]=True
                if not peak and STOPS[r] and low[j]<=h["stop"]:
                    if i==h["date"] or lower[j]:h["forced"]=True
                    else:exit_trade(j,h["stop"],"intraday");continue
                if sig[i,j,r]<0:h["exit"]=True
            nav=cash+sum(h["u"]*(0. if stress and stale[j,i] else mark[j,i]) for j,h in held.items())
            maxerr=max(maxerr,abs(nav-row.nav),abs(cash-row.cash))
        original=logs[logs.policy==name]
        ref=pd.DataFrame(expected,columns=["date","symbol","side","price","units","reason"])
        pd.testing.assert_frame_equal(ref[["date","symbol","side","reason"]],original[["date","symbol","side","reason"]].reset_index(drop=True))
        np.testing.assert_allclose(ref[["price","units"]],original[["price","units"]],rtol=1e-9,atol=1e-8)
        assert maxerr<1e-5,(name,maxerr)
        evidence.append(dict(policy=name,orders=len(ref),days=len(curve),max_error=maxerr))
    dump(OUT/("peak_order_audit.json" if peak else "order_audit.json"),evidence)
    print("independent policies",len(evidence),"orders",sum(x["orders"] for x in evidence),"error",max(x["max_error"] for x in evidence))


if __name__=="__main__":main("--peak" in sys.argv)
