"""Independent cross-section denominators, raw entry prices, T+1 ledgers and event checks."""
import numpy as np
import pandas as pd
from market_recovery import HERE,OUT,BASE,PREVIOUS,J,load,dump
from study import loadpan


def metrics():
    sy,ds,p=load(BASE/"lifetime");g=pd.read_parquet(OUT/"range_metrics.parquet")
    warm=np.full(len(sy),len(ds))
    for j in range(len(sy)):
        good=np.flatnonzero(p["volume"][j]>0)
        if len(good)>=101:warm[j]=good[100]
    e=pd.read_csv(HERE/"range_dates.csv")
    rng=np.random.default_rng(86113)
    idx=np.unique(np.r_[rng.integers(160,len(ds),55),ds.get_indexer(pd.to_datetime(e.signal.sample(35,random_state=9)))])
    for t in idx:
        active=(warm<=t)&np.all(p["volume"][:,t-20:t+1]>0,axis=1)
        j=np.flatnonzero(active);l=p["low"][j,t];h=p["high"][j,t];c=p["close"][j,t];last=p["close"][j,t-1]
        floor=np.min(p["low"][j,t-20:t],axis=1)
        low=l<floor*(1-1e-10);deep=l<=last*.97
        row=g.iloc[t]
        assert (row.eligible,row.new_low,row.recovered,row.upper,row.adv,row.deep_low,row.half_recovered)==(
            len(j),low.sum(),(low&(c>=floor)).sum(),(c>(l+h)*.5).sum(),(c>last).sum(),deep.sum(),(deep&(c>=.5*(last+l))).sum())
        ja=np.flatnonzero(active&(p["volume"][:,t-21]>0))
        prev=p["close"][ja,t-21:t-1];lo=p["low"][ja,t-20:t];hi=p["high"][ja,t-20:t]
        atr=np.maximum(hi-lo,np.maximum(abs(hi-prev),abs(lo-prev))).mean(axis=1)
        pc=p["close"][ja,t-1];today=p["low"][ja,t];recovered=p["close"][ja,t]>=.5*(today+pc)
        f=(pc-today)>=atr;large=(pc-today)>=1.5*atr
        assert row.atr_n==len(ja)
        if len(ja)>=100:
            np.testing.assert_allclose([row.atr_deep,row.big_deep],[f.mean(),large.mean()],rtol=1e-12)
            if f.any():np.testing.assert_allclose(row.atr_repair,recovered[f].mean())
    return len(idx)


def accounts(family="depth"):
    names,ds,p=loadpan("all");start=ds.searchsorted("2022");end=ds.searchsorted("2025-12-31",side="right")
    native=pd.read_parquet(OUT/f"{family}_main.parquet")
    if family=="final":native=pd.concat([native,pd.read_parquet(OUT/"friction_main.parquet")],ignore_index=True)
    native=native.set_index(["symbol","rule","account","mode"])
    s=pd.read_csv(OUT/("depth_present.txt" if family=="depth" else "failure_present.txt"),sep=" ");bits=s.signals.to_numpy(dtype=np.uint64);actions=s.nat_pre_both.to_numpy()
    market=pd.read_parquet(OUT/"daily.parquet").ew_index.reindex(ds)
    ma=market.rolling(20).mean().to_numpy();market=market.to_numpy()
    wash=pd.read_csv(BASE/"market.txt",sep=" ").wash.to_numpy()
    rr=np.load(J/"indicator_selection/raw_open.npy",mmap_mode="r")
    methods=[("base","base",None,0,0,0,0),("intraday","plus50",0,.5,.06,.08,10),("twenty","plus100",0,1,0,0,20),
             ("wide","plus100",0,1,.12,.08,20),("wide","plus75",0,.75,.12,.08,20),("wide","alone",0,1,.12,.08,20),
             ("mixed20","dual",9,1,0,0,20),("mixed12","dual",9,1,.12,.08,20),
             ("dip_sizing","adaptive",0,1,.12,.08,20),("shallow_sizing","adaptive",0,1,.12,.08,20)]
    if family=="final":
        methods=[(k,acct,0 if k!="base_filtered" else None,1 if acct=="plus100" else .5,0,.08,40)
                 for k in ("longstop","longfloor","confirm20","confirm20_floor","longstop_filtered","longfloor_filtered","confirm_filtered","base_filtered") for acct in ("plus50","plus100")]
    if family=="failure":
        methods=[(k,"plus100",0,1,0,sl,h) for k,sl,h in [("twenty",0,20),("stop8",.08,20),("floor",0,20),("floor_stop8",.08,20),("stop8_long",.08,40),("market_trail",0,20),("cash_brake",0,20),("all_brake",0,20)]]
    traces=[];errors=[];cases=0;recoveries=[]
    transfers={"600837.SH":("601211.SH",6200,"2025-03-17"),"002013.SZ":("600372.SH",6647,"2023-04-19"),"300114.SZ":("302132.SZ",10000,"2025-02-17")}
    for name in ("002290.SZ","688599.SH","000001.SZ","600695.SH","300750.SZ","000587.SZ",*transfers):
        j=list(names).index(name);valid=p["volume"][j]>0
        anchor=np.flatnonzero((ds>="2022")&valid&(np.cumsum(valid)>=100))[0]
        frame=np.column_stack([p[k][j] for k in ("open","high","low","close","volume","flags")])
        from data import DATA
        manifest=pd.read_csv(J/"universe.csv").set_index("symbol")
        original=pd.read_parquet(DATA/manifest.at[name,"source"],columns=["datetime","close"]).set_index("datetime").close.reindex(ds)
        cents=(original[valid]*100).round()
        cutoff=cents.reindex(ds).ffill().shift().to_numpy()
        trailing=cents.rolling(20,min_periods=1).min().reindex(ds).ffill().shift().to_numpy()
        for key,account,bit,weight,target,stop,length in methods:
            for mode in range(5 if family=="final" else 4):
                fee=.002 if mode in (1,4) else .001;lots=mode>=3
                shares=0.;cash=100000.;peak=cash;worst=0.;prior=0.;age=10000
                keep=False;held=buys=sells=extra=0;kind="";money=0.
                for t in range(start,end):
                    op,hi,lo,cl,vol,flag=frame[t];ok=vol>0;had=shares>0
                    action=actions[t] if account!="alone" else 0
                    old=account!="alone" and valid[t-1] and wash[t-1] and t>anchor
                    flags=int(bits[t-1]);additional=bit is not None and (flags&(1<<bit)) and valid[t-1] and t>anchor
                    secondary=key.startswith("mixed") and flags&(1<<10) and valid[t-1] and t>anchor
                    if key.endswith("filtered"):
                        if trailing[t]<=100:action=min(0,action);old=False;additional=False
                        if had and cutoff[t]<=100:keep=True
                    flat=mode>=2 and ok and prior>0 and abs(hi-lo)<1e-9;up=flat and op>1.047*prior;down=flat and op<.953*prior
                    sale=None
                    if had:
                        keep|=bool(kind=="holiday" and action==-1)
                        if flag==2:sale=0.
                        elif ok:
                            if keep or (kind!="holiday" and (op<=floor or op>=cap)):
                                if not down:sale=op
                                elif kind!="holiday" and op<=floor:keep=True
                            elif kind!="holiday" and lo<=floor:
                                if down:keep=True
                                else:sale=floor
                            elif kind!="holiday" and hi>=cap and not down:sale=cap
                        if sale is None and kind=="holiday" and action==-2:
                            if ok and not down:sale=cl
                            else:keep=True
                    if sale is not None:
                        v=sale*shares;cash+=v-min(v,max(5. if lots else 0.,fee*v));shares=0.;keep=False;sells+=1
                        if mode in (0,3) and name=="002290.SZ" and account=="plus100" and kind=="extra":
                            traces.append(dict(symbol=name,policy=key,mode=mode,entry=entry_date,exit=str(ds[t].date()),net=(cash-before)/spent))
                    if not had and t>anchor and ok and not up and cash>0 and (action>0 or old or additional or secondary):
                        kind="holiday" if action>0 else "old" if old else "extra"
                        price=cl if action==2 else op
                        size=1. if kind=="holiday" else .5 if kind=="old" else .25 if secondary else weight
                        if kind=="extra" and key.endswith("_sizing"):
                            size=1. if (key=="dip_sizing")==bool(flags&(1<<11)) else .25
                        if key=="all_brake" or (key=="cash_brake" and kind=="extra"):
                            size=min(size,.25 if 1-cash/peak>=.10 else .5 if 1-cash/peak>=.05 else 1.)
                        budget=cash*size;v=budget/(1+fee)
                        if lots:
                            lot=100*rr[j,t]*(cl/op if action==2 else 1.)
                            count=int(v/lot);count-=count>0 and count*lot+max(5.,count*lot*fee)>budget+1e-7
                            v=count*lot if count>=(2 if name.startswith("688") else 1) else 0.
                        if v>1e-8:
                            buys+=1;extra+=kind=="extra";held=0;before=cash;spent=v+max(5. if lots else 0.,v*fee)
                            cash-=spent;shares=v/price;entry_date=str(ds[t].date())
                            if lots:raw_shares=round(v/(rr[j,t]*(cl/op if action==2 else 1.)))
                            level=min(market[t-1],market[t-2]);high_market=market[t]
                            if kind=="old" or secondary:tp,sl,timeout=.06,.08,10
                            else:tp,sl,timeout=target,stop,length
                            floor=price*(1-sl) if sl else -np.inf;cap=price*(1+tp) if tp else np.inf
                            keep=kind!="holiday" and lo<=floor
                    if ok and shares>0:
                        held+=1;keep|=kind!="holiday" and held>=timeout
                        if kind=="extra" and key.startswith("confirm") and held==20 and not(cl>price and market[t]>ma[t]):keep=True
                    if shares and kind=="extra":
                        high_market=max(high_market,market[t])
                        if ("floor" in key or key=="confirm_filtered") and market[t]<level:keep=True
                        if key=="market_trail" and market[t]<=high_market*.95:keep=True
                    if ok:age=0;prior=cl
                    else:
                        age+=1
                        if flag==2:prior=0.
                    mark=0. if mode>=2 and age>=60 else prior
                    value=cash+shares*mark;peak=max(peak,value);worst=max(worst,1-value/peak)
                    money+=shares*mark/value if value>0 else 0.
                r=native.loc[(name,key,account,mode)]
                dif=max(abs(value/1e5-r.nav),abs(worst-r.mdd),abs(money/(end-start)-r.weight))
                assert dif<2e-9 and (buys,sells,extra)==(r.buys,r.sells,r.new_buys),(name,key,mode,dif,buys,sells,extra,r.to_dict())
                cases+=1;errors.append(dif)
                if family=="final" and mode==3 and shares>0 and name in transfers and key in ("confirm_filtered","longstop") and account=="plus100":
                    successor,ratio,listed=transfers[name]
                    action_records=pd.read_parquet(J/"market_actions.parquet")
                    actions_after=action_records[(action_records.symbol==name)&(action_records.date>int(entry_date.replace("-","")))&(action_records.date<=int(listed.replace("-","")))&action_records.category.isin([1,11,12,13,14,15])]
                    assert actions_after.empty
                    q=pd.read_parquet(DATA/manifest.at[successor,"source"]).set_index("datetime").loc[listed]
                    assert q.volume>0 and q.high>q.low
                    qty=raw_shares*ratio//10000;upper=(raw_shares*ratio+9999)//10000
                    liquidation=lambda n:(cash+n*q.open-max(5.,n*q.open*.001))/1e5-1
                    recoveries.append(dict(rule=key,old=name,successor=successor,bought=entry_date,listed=listed,
                        shares_before=raw_shares,shares_low=qty,shares_high=upper,model=r.nav-1,
                        first_open_low=liquidation(qty),first_open_high=liquidation(upper)))
    output="example_trades.csv" if family=="depth" else family+"_example_trades.csv"
    pd.DataFrame(traces).to_csv(HERE/output,index=False,encoding="utf-8-sig")
    if family=="final":
        assert len(recoveries)==6
        pd.DataFrame(recoveries).to_csv(HERE/"transfer_sensitivity.csv",index=False,encoding="utf-8-sig")
    return cases,max(errors)


if __name__=="__main__":
    days=metrics();runs={k:accounts(k) for k in ("depth","failure","final")}
    dump(HERE/"ledger_checks.json",dict(market_dates=days,portfolios=sum(n for n,_ in runs.values()),max_nav_dd_weight_error=max(err for _,err in runs.values()),by_family=runs));print(days,runs)
