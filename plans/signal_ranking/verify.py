"""Audit time cutoffs, all opportunity labels and the two account ledgers."""
import json
import numpy as np
import pandas as pd

from events import FEATURES,HERE,OUT,PRIOR,STOPS,features,completed_weeks,loadpan,dump,sha
from models import build,MODELS
from followup import build as build_extra
from ledger import market_marks


def labels(d,pan,signal,n,rule=2):
    group=0;largest=0.
    for j,g in d.groupby("j"):
        v=pan["volume"][j]>0;valid=np.flatnonzero(v)
        codes=signal[:,j,rule]
        # Precompute all sell signals translated to the next actually quoted open.
        trigger=np.flatnonzero(codes<0);where=valid.searchsorted(trigger,side="right")
        exit_dates=valid[where[where<len(valid)]]
        for e in g.itertuples():
            t=e.t
            if not v[t]:
                assert e.status=="unfilled" and e.exit<0
                continue
            entry=pan["open"][j,t];stop=entry*(1-STOPS[rule]) if STOPS[rule] else -np.inf
            k=np.searchsorted(exit_dates,t,side="right")
            indicator=exit_dates[k] if k<len(exit_dates) else n
            future=valid[(valid>t)&(valid<=indicator)]
            if len(future) and pan["low"][j,t]<=stop:indicator=future[0]
            stopdays=future[pan["low"][j,future]<=stop]
            firststop=stopdays[0] if len(stopdays) else n
            quarant=np.flatnonzero(pan["flags"][j,t+1:min(indicator,firststop)+1]==2)
            sale=min(indicator,firststop)
            if len(quarant):sale=t+1+quarant[0];px=0.
            elif sale<n:px=pan["open"][j,sale] if indicator<=firststop else min(stop,pan["open"][j,sale])
            else:
                assert e.exit<0 and e.status=="open_end";continue
            assert e.exit==sale,(e,sale)
            largest=max(largest,abs(e.net-(px/entry*.999/1.001-1)));group+=1
    assert largest<1e-11
    return group,largest


def ledger(stage,dates,names,marks,stale,labels_by_id):
    df=pd.read_csv(OUT/f"{stage}_curve.csv");log=pd.read_csv(OUT/f"{stage}_fills.csv")
    groups={k:g for k,g in log.groupby("policy")};ids={s:j for j,s in enumerate(names)}
    maxerr=0.;attrib=[];label_matches=0
    for name,g in df.groupby("policy"):
        l=groups[name].copy();ts=dates.get_indexer(pd.to_datetime(g.date));start,end=ts[0],ts[-1];N=len(ts)
        l["t"]=dates.get_indexer(pd.to_datetime(l.date));l["value"]=l.price*l.units
        cash=np.zeros(N);inv=np.zeros(N);pos=np.zeros(N,int);last=dates.searchsorted("2025-12-31",side="right")-1 if stage=="main" else end
        for side,sgn in [("B",1),("S",-1)]:
            part=l[l.side==side];np.add.at(cash,part.t-start,-sgn*part.value-part.fee)
            np.add.at(pos,part.t-start,sgn)
        cash=100000+np.cumsum(cash);assert np.array_equal(pos.cumsum(),g.positions)
        buys=l[l.side=="B"].copy();sells=l[l.side=="S"].copy()
        for z in [buys,sells]:z["seq"]=z.groupby("symbol").cumcount()
        both=buys.merge(sells[["symbol","seq","t","units","value","fee","pnl"]],on=["symbol","seq"],how="left",suffixes=("","_s"))
        assert both.t_s.notna().sum()==len(sells)
        pnl={}
        for row in both.itertuples():
            b=row.t;s=int(row.t_s) if pd.notna(row.t_s) else end+1
            assert b<s
            j=ids[row.symbol];px=marks[j,b:s]
            restricted="stress" in name or "lots" in name
            if restricted:px=np.where(stale[j,b:s],0,px)
            inv[b-start:s-start]+=row.units*px
            if s<=end:assert np.isclose(row.units,row.units_s) and np.isclose(row.pnl_s,row.value_s-row.fee_s-row.value-row.fee,atol=1e-7)
            if name.endswith("/10") and s<=end:
                sale,net=labels_by_id[(b,j)]
                assert sale==s and abs(net-row.pnl_s/(row.value+row.fee))<1e-10,(name,row.symbol,b,s)
                label_matches+=1
            if b<=last:
                gain=row.pnl_s if s<=last else row.units*(0. if restricted and stale[j,last] else marks[j,last])-row.value-row.fee
                pnl[row.symbol]=pnl.get(row.symbol,0)+gain
        err=max(abs(cash-g.cash).max(),abs(cash+inv-g.nav).max())
        maxerr=max(maxerr,err);assert err<1e-5,(name,err)
        assert abs(sum(pnl.values())-(g.nav.iloc[last-start]-100000))<1e-5
        if stage=="main":
            attrib.extend(dict(policy=name,symbol=s,contribution=v/100000) for s,v in pnl.items())
    return dict(books=df.policy.nunique(),daily=len(df),fills=len(log),independent_funded_labels=label_matches,max_rmb_error=maxerr),attrib


def main():
    names,dates,pan=loadpan("all");n=len(dates)
    signals=np.memmap(PRIOR/"full_signals.bin",dtype="i1",mode="r",shape=(n,len(names),6))
    d=pd.read_parquet(OUT/"events.parquet");s=pd.read_parquet(OUT/"scored.parquet");extra=pd.read_parquet(OUT/"gated.parquet")
    count,err=labels(d,pan,signals,n)
    weeks=pd.read_csv(PRIOR/"sessions.txt",sep=" ",header=None).iloc[:,3].to_numpy()
    amount=np.load(PRIOR/"amount.npy",mmap_mode="r")
    prefix_checks=[]
    for cutoff in ["2021-07-14","2024-07-17","2025-12-31"]:
        cut=dates.get_loc(cutoff);dd=d[d.t<=cut].copy()
        unresolved=dd.exit>cut;dd.loc[unresolved,["net","terminal"]]=np.nan;dd.loc[unresolved,"exit"]=-1
        re,_=build(dd,dates);rg,_=build_extra(dd,dates)
        for src,test,cols in [(s,re,MODELS),(extra,rg,["tree","gate_ridge","gate_median","gate_week",*(f"gate_hash{k}" for k in range(1,11)),*(f"half_hash{k}" for k in range(1,11))])]:
            a=src[src.t<=cut].set_index(["t","j"])[cols];b=test.set_index(["t","j"])[cols]
            pd.testing.assert_frame_equal(a,b,rtol=1e-13,atol=1e-13)
        # Cut raw price arrays mid-week and recompute each feature on observed candidate events.
        sample=dd.tail(50);ds=dates[:cut+1];ends=completed_weeks(ds)
        for j,g in sample.groupby("j"):
            prices={k:pan[k][j,:cut+1] for k in ("high","low","close")}
            fresh=features(prices,pan["volume"][j,:cut+1],amount[j,:cut+1],ds,weeks[:cut+1],ends)
            np.testing.assert_allclose(fresh.to_numpy()[g.signal],g[FEATURES[:-1]].to_numpy(),rtol=1e-10,atol=1e-11)
        prefix_checks.append(dict(cutoff=cutoff,scored_rows=len(re),raw_feature_rows=len(sample),purged=int(unresolved.sum())))
    marks,stale=market_marks(pan);audits={}
    label_map={(r.t,r.j):(r.exit,r.net) for r in d.itertuples()}
    for stage in ["main","continuous"]:
        audits[stage],a=ledger(stage,dates,names,marks,stale,label_map)
        if a:pd.DataFrame(a).to_parquet(OUT/"attribution.parquet",index=False)
    old=pd.read_csv(PRIOR/"main_curve.csv").query("policy=='macd/low_vol/weekly/10'").reset_index(drop=True)
    new=pd.read_csv(OUT/"main_curve.csv").query("policy=='baseline/weekly/10'").reset_index(drop=True)
    pd.testing.assert_frame_equal(old.drop(columns="policy"),new.drop(columns="policy"),check_exact=True)
    prev=pd.read_csv(PRIOR/"main_fills.csv").query("policy=='macd/low_vol/weekly/10'").reset_index(drop=True)
    now=pd.read_csv(OUT/"main_fills.csv").query("policy=='baseline/weekly/10'").reset_index(drop=True)
    pd.testing.assert_frame_equal(prev.drop(columns="policy"),now.drop(columns="policy"),check_exact=True)
    dump(HERE/"checks.json",dict(label_rows=len(d),independent_closed_labels=count,label_error=err,prefix_tests=prefix_checks,
              prior_nav_matches=len(old),prior_fill_matches=len(now),ledgers=audits,
              protocol=sha(HERE/"PROTOCOL.md"),inputs={k:sha(PRIOR/k) for k in ["sessions.txt","full_signals.bin","features.parquet","amount.npy"]}))
    print("Verified",count,"closed outcomes and",audits,flush=True)


if __name__=="__main__":main()
