"""Independent event votes and constrained cash ledger for the leading sizing comparisons."""
import numpy as np
import pandas as pd
import sys
from peer_data import HERE,OUT,BASE,PREVIOUS,J,load,dump
from study import loadpan


def main():
    sy,ds,p=loadpan("all")
    all_names,all_dates,all_p=load(BASE/"lifetime");mapping=np.load(OUT/"groups.npz")
    market=pd.read_csv(BASE/"market.txt",sep=" ")
    cal=pd.read_csv(OUT/"days_present.txt",sep=" ").nat_pre_both.to_numpy()
    wash=market.wash.to_numpy()
    vote=np.memmap(OUT/"votes_present.bin",dtype=np.uint8,mode="r",shape=(len(ds),len(sy)))
    raw_open=np.load(J/"indicator_selection/raw_open.npy",mmap_mode="r")
    start=ds.searchsorted("2022");end=ds.searchsorted("2025-12-31",side="right")
    price_filter="--price" in sys.argv
    expected=pd.read_parquet(OUT/("price_main.parquet" if price_filter else "size_main.parquet")).set_index(["symbol","rule","mode"])
    market_full=pd.read_csv(BASE/"lifetime/market.txt",sep=" ")
    tdays=np.flatnonzero(((cal>0)|np.r_[False,wash[:-1].astype(bool)])&(ds>="2022")&(ds<"2026"))
    cases=0;err=0.;votes=0;traces=[];merger=[]
    targets=["002290.SZ","688599.SH","000001.SZ","600036.SH","600734.SH","300750.SZ"]
    exchanges={"600837.SH":("601211.SH",6200,"2025-03-17"),"002013.SZ":("600372.SH",6647,"2023-04-19"),
               "300114.SZ":("302132.SZ",10000,"2025-02-17")}
    if price_filter:targets+=["000587.SZ","002459.SZ","600695.SH",*exchanges]
    for name in targets:
        j=list(sy).index(name);i=list(all_names).index(name)
        seq=pd.Series(all_p["close"][i],index=all_dates).where(all_p["volume"][i]>0).dropna()
        own_ma=seq.rolling(60).mean()
        for t in tdays:
            y=all_dates.get_loc(ds[t])-1;q=str(all_dates[y].to_period("Q").ordinal)
            c=seq.get(all_dates[y],np.nan);ma=own_ma.get(all_dates[y],np.nan)
            code=int(c>ma)+2*int(market_full.breadth[y]>=.5)+64*int(np.isfinite(ma))
            for kind,bit in [("p",2),("r",4)]:
                group=mapping[q+kind][i];group=group[group>=0]
                rs=[all_p["close"][other,y]/all_p["close"][other,y-20]-1 for other in group if np.all(all_p["volume"][other,y-20:y+1]>0)]
                if len(rs)>=5:
                    code|=1<<(bit+1)
                    if np.mean(np.array(rs)>0)>=.6:code|=1<<bit
            assert int(vote[t,j])==code,(name,ds[t],code,vote[t,j]);votes+=1
        frame=np.column_stack([p[k][j] for k in ("open","high","low","close","volume","flags")])
        anchor=np.flatnonzero((frame[:,4]>0)&(np.cumsum(frame[:,4]>0)>=100)&(ds>="2022"))[0]
        if price_filter:
            from data import DATA
            manifest=pd.read_csv(J/"universe.csv").set_index("symbol")
            source=pd.read_parquet(DATA/manifest.at[name,"source"],columns=["datetime","close"]).set_index("datetime").close.reindex(ds)
            cents=(source[frame[:,4]>0]*100).round()
            reconstructed=(100*raw_open[j][frame[:,4]>0]*frame[frame[:,4]>0,3]/frame[frame[:,4]>0,0]).round()
            np.testing.assert_array_equal(cents,reconstructed)
            rawprior=cents.reindex(ds).ffill().shift(1).to_numpy()
            lowprior=cents.rolling(20,min_periods=1).min().reindex(ds).ffill().shift(1).to_numpy()
            liquidity=pd.Series(frame[:,4]>0).rolling(20,min_periods=1).sum().shift().to_numpy()
        rules=("sixty_five","peer_only","peer_opposite","random_peer_only","trend","contrary","holiday_trend","holiday_contra","event_mean","holiday_full","panic_full")
        if price_filter:rules=("unchanged","last_one","recent_one","recent_exit","last_two","low_quarter","liquid_exit")
        for mode in range(4):
            fee=.002 if mode==1 else .001;lots=mode==3
            for rule in rules:
                cash=100000.;qty=0.;entry=0.;holding_panic=False;forced=False;held=buys=sells=0
                peak=100000.;maxdd=0.;mark=0.;age=99999
                trace=price_filter and name in ("000587.SZ","002290.SZ",*exchanges) and mode in (0,3) and rule in ("unchanged","recent_exit")
                for t in range(start,end):
                    o,h,l,c,v,flag=frame[t];ok=v>0;had=qty>0
                    flat=mode>=2 and ok and mark>0 and abs(h-l)<1e-9
                    down=flat and o<mark*.953;up=flat and o>mark*1.047
                    action=cal[t];old_signal=t>anchor and wash[t-1] and frame[t-1,4]>0
                    price=None
                    if had:
                        if price_filter and rule in ("recent_exit","liquid_exit") and rawprior[t]<=100:forced=True
                        forced|=bool(not holding_panic and action==-1)
                        if flag==2:price=0.
                        elif ok:
                            if forced or (holding_panic and (o<=.92*entry or o>=1.06*entry)):
                                if not down:price=o
                                elif holding_panic and o<=.92*entry:forced=True
                            elif holding_panic and l<=.92*entry:
                                if down:forced=True
                                else:price=.92*entry
                            elif holding_panic and h>=1.06*entry and not down:price=1.06*entry
                        if price is None and not holding_panic and action==-2:
                            if ok and not down:price=c
                            else:forced=True
                    if price is not None:
                        val=qty*price;received=val-min(val,max(5. if lots else 0.,val*fee))
                        if trace:traces.append(dict(symbol=name,mode=mode,rule=rule,entry=entered,exit=str(ds[t].date()),kind=leg,weight=weight,net=received/spent-1,status="closed"))
                        cash+=received;qty=0.;forced=False;sells+=1
                    if t>anchor and not had and ok and not up and (action>0 or old_signal):
                        x=int(vote[t,j]);own=bool(x&1);broad=bool(x&2);peer=bool(x&4);matched=bool(x&8);know=bool(x&64)
                        holiday=action>0;w=.75
                        if price_filter:
                            w=1. if holiday else .5
                            if (rule=="last_one" and rawprior[t]<=100) or (rule=="last_two" and rawprior[t]<=200):w=0.
                            if rule in ("recent_one","recent_exit","liquid_exit") and lowprior[t]<=100:w=0.
                            if rule=="liquid_exit" and liquidity[t]<18:w=0.
                            if rule=="low_quarter" and lowprior[t]<=100:w=.25
                        elif rule=="sixty_five":w=.65
                        elif rule in ("holiday_full","panic_full"):w=1. if holiday==(rule=="holiday_full") else .5
                        elif rule=="event_mean":
                            eligible=(vote[t]&64)>0;eligible[j]=False
                            weights=np.where(vote[t]&8,np.where(vote[t]&4,1.,.5),.75);w=weights[eligible].mean() if eligible.any() else .75
                        elif rule=="random_peer_only":
                            if know and x&32:w=1. if x&16 else .5
                        elif know and matched:
                            if rule in ("peer_only","peer_opposite"):w=1. if peer==(rule=="peer_only") else .5
                            else:
                                score=int(own)+int(broad)+int(peer)
                                reverse=(rule=="contrary" or (rule=="holiday_contra" and holiday) or (rule=="holiday_trend" and not holiday))
                                w=(1+(3-score if reverse else score))/4
                        budget=cash*w;px=c if action==2 else o;value=budget/(1+fee)
                        if lots and value>0:
                            step=100*raw_open[j,t]*(c/o if action==2 else 1.)
                            count=int(value/step);count-=count>0 and count*step+max(5.,count*step*fee)>budget+1e-7
                            value=count*step if count>=(2 if name.startswith("688") else 1) else 0.
                        if value>1e-8:
                            spent=value+max(5. if lots else 0.,fee*value);cash-=spent;qty=value/px;entry=px
                            entered=str(ds[t].date());leg="holiday" if holiday else "panic";weight=w
                            if price_filter and name in exchanges and lots:
                                old_shares=round(value/(raw_open[j,t]*(c/o if action==2 else 1.)))
                            held=0;buys+=1;holding_panic=not holiday;forced=holding_panic and l<=entry*.92
                    if qty and ok:held+=1;forced|=holding_panic and held>=10
                    if ok:age=0;mark=c
                    else:
                        age+=1
                        if flag==2:mark=0.
                    nav=cash+qty*(0. if mode>=2 and age>=60 else mark);peak=max(peak,nav);maxdd=max(maxdd,1-nav/peak)
                ref=expected.loc[(name,rule,mode)]
                delta=max(abs(nav/100000-ref.nav),abs(maxdd-ref.mdd));err=max(err,delta)
                assert delta<1e-9 and (buys,sells)==(ref.buys,ref.sells),(name,rule,mode,delta,buys,sells)
                cases+=1
                if trace and qty:traces.append(dict(symbol=name,mode=mode,rule=rule,entry=entered,exit=str(ds[end-1].date()),kind=leg,weight=weight,net=(nav-cash)/spent-1,status="open_marked"))
                if trace and qty and name in exchanges and lots:
                    successor,ratio,listed=exchanges[name]
                    act=pd.read_parquet(J/"market_actions.parquet")
                    relevant=act[(act.symbol==name)&(act.date>int(entered.replace("-","")))&(act.date<=int(listed.replace("-","")))&act.category.isin([1,11,12,13,14,15])]
                    assert relevant.empty
                    quotes=pd.read_parquet(DATA/manifest.at[successor,"source"]).set_index("datetime")
                    quote=quotes.loc[listed];assert quote.volume>0 and quote.high>quote.low
                    ix=ds.get_loc(entered)
                    assert leg=="holiday" and cal[ix]==1
                    planned=ds[ix+1+np.flatnonzero(cal[ix+1:]<0)[0]]
                    assert cal[ds.get_loc(planned)]==-1
                    trade_date=max(planned,pd.Timestamp(listed));later=quotes.loc[trade_date]
                    assert later.volume>0 and later.high>later.low
                    assert old_shares%100==0
                    new_shares=old_shares*ratio//10000;upper=(old_shares*ratio+9999)//10000;value=new_shares*quote.open
                    received=value-max(5.,value*.001)
                    merger.append(dict(symbol=name,successor=successor,rule=rule,entry=entered,old_shares=old_shares,
                        ratio=ratio/10000,new_shares=new_shares,max_shares=upper,first_sale=listed,assumed_open=quote.open,cash_before=cash,
                        exit_fee=max(5.,value*.001),stress_return=nav/1e5-1,counterfactual_return=(cash+received)/1e5-1,
                        upper_return=(cash+upper*quote.open-max(5.,upper*quote.open*.001))/1e5-1,
                        original_planned_exit=str(planned.date()),realizable_planned_exit=str(trade_date.date()),
                        planned_return=(cash+new_shares*later.open-max(5.,new_shares*later.open*.001))/1e5-1))
    dump(HERE/("price_audit.json" if price_filter else "size_audit.json"),dict(stock_ledgers=cases,vote_words=votes,maximum_error=err))
    if price_filter:pd.DataFrame(traces).to_csv(OUT/"focus_orders.csv",index=False,encoding="utf-8-sig")
    if price_filter:
        assert len(merger)==6
        full=pd.DataFrame(merger)
        full.to_csv(OUT/"merger_ledger.csv",index=False,encoding="utf-8-sig")
        full.drop(columns=["assumed_open","cash_before","exit_fee"]).to_csv(HERE/"merger_check.csv",index=False,encoding="utf-8-sig")
        sensitivity=[]
        holdings=pd.read_parquet(OUT/"price_main.parquet",filters=[("mode","==",3),("ready","==",1)])
        for rule in ("unchanged","recent_exit"):
            original=holdings[holdings.rule==rule].set_index("symbol").nav
            shifted=original.copy()
            for r in merger:
                if r["rule"]==rule:shifted.at[r["symbol"]]=1+r["counterfactual_return"]
            for key,series in [("archived_stress",original),("three_successors_at_first_open",shifted)]:
                sensitivity.append(dict(rule=rule,case=key,n=len(series),positive=int(series.gt(1+1e-10).sum()),
                    median=series.median()-1,worst=series.min()-1,worst_name=series.idxmin(),loss50=int(series.lt(.5).sum())))
        pd.DataFrame(sensitivity).to_csv(HERE/"merger_sensitivity.csv",index=False,encoding="utf-8-sig")
    print(cases,votes,err)


if __name__=="__main__":main()
