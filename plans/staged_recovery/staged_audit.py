"""Scalar reference: recover entry batches from dated source quotes, calculate each order and cash balance."""
import numpy as np
import pandas as pd
from study_stage import HERE,OUT,PRIOR,BASE,J,dump
from study import loadpan
from past_event import NAMES
from risk_frequency import NAMES as FREQUENCY_NAMES
from data import DATA

STAGE={"full":(1,"never"),"half":(.5,"never"),"base":(0,"never"),"quarter_both":(.25,"both"),
       "half_both":(.5,"both"),"quarter_six":(.25,"six"),"stock_only":(.25,"stock"),"market_only":(.25,"market"),
       "timed3":(.25,"timed"),"both_after3":(.25,"after"),"falling":(.25,"down"),"ladder":(.25,"ladder"),
       "breakeven":(.25,"break"),"cap_only":(.25,"cap"),"risk2":(.25,"risk2"),"risk4":(.25,"risk4")}
G_NAMES=["paper_quarter","paper_cash","paper_exit","paper_ma","paper_inverse","real_reset","real_timid","floor_reset","floor_timid","risk_paper","risk_real","risk_floor","risk_timid"]
F_NAMES=["all65","all85","cluster63","first126","reverse126","sqrt126","linear252","risk_random","event_average","combined126","quota6","quota10","quota15","annual10","allquota10","allquota15"]


def dated_weights(prefix,names,targets):
    d=pd.read_csv(OUT/"history_present.txt",sep=" ")
    events=[(i,k) for i,bits in enumerate(d["flags"]) for k in range(5) if bits&(1<<k)]
    labels=NAMES if prefix=="history" else FREQUENCY_NAMES
    file=np.memmap(OUT/f"{prefix}_present.bin",mode="r",dtype="<u2",shape=(len(events),len(names),len(labels)))
    return {name:{event:file[i,j,:].astype(float)/1e4 for i,event in enumerate(events)} for name,j in targets.items()}


def order(cash,maximum,price,raw,rate,lots,minlot):
    budget=min(cash,max(0.,maximum))
    if budget<1e-8:return 0.,0.,0.
    value=budget/(1+rate)
    if lots:
        lot=raw*100;n=int(value/lot)
        if n and n*lot+max(5.,rate*n*lot)>budget+1e-7:n-=1
        value=n*lot if n>=minlot else 0.
    if not value:return 0.,0.,0.
    fee=max(5. if lots else 0.,value*rate)
    return value/price,value+fee,fee


def simulate(name,method,family,mode,x,hist,freq,shadow=None,capital=100000.,collect=False,shared=None):
    dates,frames,idx,ma,actions,wash,signals,cheap,recent,prevraw,anchor,begin,end=x
    start_weight,style=STAGE.get(method,(1,"never"))
    cash=capital;qty=0.;peak=seg=capital;dd=money=fees=0.;last=0.;stale=99999
    force=pending=False;stage=held=buys=sells=adds=entries=locked=0;kind="";trace=[];path=[]
    stopped=small=False;since=-1;trough=0.;pauses=off=alerts=0;charges=[];spring_order=0;post_spring=False
    fee=.002 if mode in (1,4) else .001;lot_mode=mode>=3;minimum=2 if name.startswith("688") else 1
    gmode={"risk_paper":"paper_cash","risk_real":"real_reset","risk_floor":"floor_reset","risk_timid":"floor_timid"}.get(method,method) if family=="guard" else ""
    isguard=gmode in G_NAMES
    ispaper=gmode.startswith("paper")
    protect=gmode in ("floor_reset","floor_timid")
    global_peak=gmode in ("floor_timid","real_timid")
    ids=NAMES if family=="weighted" else FREQUENCY_NAMES
    method_col=ids.index(method) if family in ("weighted","freq") else -1
    for t in range(begin,end):
        op,high,low,close,vol,flag=frames[t];ok=vol>0;had=qty>0;action=actions[t]
        if recent[t] and action>0:action=0
        panic=t>anchor and wash[t-1] and frames[t-1,4]>0 and not recent[t]
        fresh=t>anchor and signals[t-1] and frames[t-1,4]>0 and not recent[t]
        leg=(1 if action==1 else 0 if dates[t].month<4 else 2) if action>0 else 3 if panic else 4 if fresh else -1
        fit=.5 if leg==3 else 1.;risk_cost=0.
        if family in ("weighted","freq") and leg>=0:
            vec=(hist if family=="weighted" else freq)[(t,leg)]
            fit=vec[method_col]
            if method in ("quota6","quota10","quota15","annual10","allquota10","allquota15") and not had and (leg>=3 or method.startswith("allquota")):
                bound=.06 if method=="quota6" else .15 if method in ("quota15","allquota15") else .1
                h=252 if method=="annual10" else 126;charges=[(d,a) for d,a in charges if t-d<=h]
                risk_cost=vec[-1]
                if risk_cost>0:fit=min(fit,max(0.,bound-sum(a for _,a in charges))/risk_cost)
        elif family in ("spring","cluster") and leg>=0:
            fit=shared[(t,leg)]
        elif family=="guard":
            if method=="half_all":fit*=.5
            if method.startswith("risk_") or method=="new_risk":
                if leg==4:fit=hist[(t,leg)][NAMES.index("new_risk")]
            factor=1.
            if stopped:
                off+=1
                factor=.25 if gmode=="paper_quarter" else 0.
            if gmode=="paper_inverse":factor=float(stopped)
            if small:factor=min(factor,.25)
            fit*=factor
        elif leg==4:fit=start_weight
        regular_stop=0. if not had or kind=="holiday" else stop
        hit=False
        if had and cheap[t]:force=True
        if had and stopped and isguard and (gmode in ("paper_exit","paper_ma") or not ispaper):force=True
        if had and kind=="holiday" and action==-1:force=True
        sp=family=="spring" and post_spring and kind=="holiday"
        if had and sp and "_stop" in method:regular_stop=seed*.92
        if had and sp and spring_order==2:force=True
        flat=mode>=2 and ok and last>0 and abs(high-low)<1e-9
        down=flat and op<.953*last;up=flat and op>1.047*last
        before_peak=peak if global_peak else seg
        def barrier_price():
            need=.88*before_peak-cash
            if not qty or need<=0:return 0.
            return max(need/(1-fee),need+(5. if lot_mode else 0))/qty
        line=barrier_price() if protect and not stopped and not small else 0.
        old_qty=qty;px=None;portion=0.;new_fill=False
        if had:
            must_open=force or op<=regular_stop or (kind=="panic" and op>=take)
            if line>0 and ok:
                hit=op<=line or (not must_open and line>=regular_stop and low<=line)
            if flag==2:px=0.;portion=qty
            elif ok and must_open:
                if not down:px=op;portion=qty
                elif force or op<=regular_stop:force=True
            elif ok and hit:
                if down:force=True
                else:px=min(op,line);portion=qty
            elif ok:
                if kind=="extra" and pending and not recent[t] and not up:
                    limit=last*1.02;restricted=style in ("cap","risk2","risk4")
                    budget=min(cash,initial*.25) if style=="ladder" and stage==1 else cash
                    if style in ("risk2","risk4"):
                        risk=.02 if style=="risk2" else .04;raised=max(stop,seed)
                        room=cash+qty*raised*(1-fee)-initial*(1-risk)-(10. if lot_mode else 0.)
                        unit_risk=limit*(1+fee)-raised*(1-fee)
                        budget=min(budget,max(0,room)/unit_risk*op*(1+fee)) if unit_risk>0 else 0.
                    if not restricted or op<=limit*(1+1e-12):
                        part,spent,charge=order(cash,budget,op,prevraw[t],fee,lot_mode,minimum)
                        if part:
                            cash-=spent;qty+=part;fees+=charge;buys+=1;adds+=1;stage+=1;new_fill=True
                            if style in ("break","cap","risk2","risk4"):stop=max(stop,seed)
                            if collect:trace.append((str(dates[t].date()),"加仓",stage,spent/initial))
                if kind!="holiday" and low<=stop:
                    if down:force=True
                    else:px=min(op,stop);portion=old_qty
                elif kind=="panic" and high>=take and not down:px=take;portion=qty
                elif sp and spring_order==1 and not down:
                    part=.5*qty
                    if lot_mode:
                        u=qty*op/prevraw[t];n=int(np.floor(u/200+1e-10))
                        part=n*100*prevraw[t]/op if n>=minimum and u-n*100>=minimum*100-1e-6 else qty
                    v=op*part;charge=min(v,max(5. if lot_mode else 0.,fee*v))
                    cash+=v-charge;qty-=part;fees+=charge;sells+=1;spring_order=0
                if px is None and sp and qty>0 and "_stop" in method and low<=seed*.92:
                    if down:force=True
                    else:px=seed*.92;portion=qty
                if px is None and qty>0 and kind=="holiday" and action==-2:
                    if down:force=True
                    else:px=close;portion=qty
            elif kind=="holiday" and action==-2:force=True
            if px is not None:
                value=px*portion;charge=min(value,max(5. if lot_mode else 0.,value*fee))
                cash+=value-charge;fees+=charge;sells+=1;qty-=portion
                if qty<=1e-13:qty=0.;force=False
                elif new_fill:force=True;locked+=1
                if collect:trace.append((str(dates[t].date()),"卖出",stage,(cash+(qty*px)-initial)/initial))
            pending=False
        if not had and leg>=0 and t>anchor and ok and not up and cash>0:
            px=close if action==2 else op;raw=prevraw[t]*(close/op if action==2 else 1.)
            initial=cash
            qty,spent,charge=order(cash,cash*fit,px,raw,fee,lot_mode,minimum)
            if qty:
                cash-=spent;fees+=charge;buys+=1;kind="holiday" if leg<=2 else "panic" if leg==3 else "extra"
                seed=px;stop=0. if leg<=2 else (.92*seed);take=1.06*seed
                held=0;stage=1;floor_market=min(idx[t-1],idx[t-2]);market_entry=idx[t-1]
                force=kind!="holiday" and low<=stop;entries+=int(kind=="extra")
                post_spring=leg==1;spring_order=0
                if post_spring and family=="spring" and "_stop" in method and low<=seed*.92:force=True
                if risk_cost>0:charges.append((t,risk_cost*spent/initial))
                if protect and not stopped and not small and (close if action==2 else low)<=barrier_price() and barrier_price()>0:hit=True;force=True
                if collect:trace.append((str(dates[t].date()),kind,stage,spent/initial))
        if qty and ok:
            held+=1
            if post_spring and family=="spring" and held==3:
                positive=close>seed;market_good=idx[t]>market_entry
                no=not (positive and market_good)
                if method.endswith("_third") or (method.endswith("_market") and not market_good) or (method.endswith("_stock") and not positive) or (method.endswith("_exit") and no):spring_order=2
                if method.endswith("_partial") and no:spring_order=1
            if kind=="panic" and held>=10:force=True
            if kind=="extra" and (held>=40 or (held==20 and not(close>seed and idx[t]>ma[t]))):force=True
        if qty and kind=="extra" and idx[t]<floor_market:force=True
        if qty and kind=="extra" and ok and not force:
            g=close/seed-1;m=idx[t]>market_entry;test=False
            if style in ("both","six","break","cap","risk2","risk4"):test=g>=(.06 if style=="six" else .03) and m
            if style=="stock":test=g>=.03
            if style=="market":test=m
            if style=="timed":test=held>=3
            if style=="after":test=held>=3 and g>=.03 and m
            if style=="down":test=g<=-.03
            if style=="ladder":test=g>=(.03 if stage==1 else .06) and m
            pending=held<=10 and cash>1e-8 and stage<(3 if style=="ladder" else 2) and test
        if ok:last=close;stale=0
        else:
            stale+=1
            if flag==2:last=0.
        mark=0. if mode>=2 and stale>=60 else last
        nav=cash+qty*mark;peak=max(peak,nav);dd=max(dd,1-nav/peak);seg=max(seg,nav)
        money+=qty*mark/nav if nav>0 else 0.;path.append(nav)
        if isguard and t>=anchor:
            i=t-begin;cur,pdd,prior,trend=shadow[i]
            if ispaper:
                if stopped:
                    if (trend if gmode=="paper_ma" else pdd<=.05):stopped=False
                elif pdd>=.10 and (gmode!="paper_ma" or prior<.10):stopped=True;pauses+=1
            elif stopped:
                trough=min(trough,cur)
                if not qty and t-since>=10 and trough>0 and cur>=trough*1.05:
                    stopped=False;seg=nav;small=global_peak and nav<peak*.95
            elif small:
                if nav>=peak*.95:small=False;seg=peak
            else:
                alerts+=hit
                if hit or 1-nav/(peak if global_peak else seg)>=(.12 if protect else .1):
                    stopped=True;pauses+=1;since=t;trough=cur
    return dict(nav=max(0,nav/capital),mdd=dd,weight=money/(end-begin),buys=buys,sells=sells,fees=fees,adds=adds,entries=entries,
                locked=locked,pauses=pauses,off=off,price_stops=alerts),np.array(path),trace


def audit():
    names,dates,p=loadpan("all");cl=pd.read_csv(PRIOR/"failure_present.txt",sep=" ");index=cl["index"].to_numpy()
    ma=pd.Series(index).rolling(20,min_periods=1).mean().to_numpy();wash=pd.read_csv(BASE/"market.txt",sep=" ").wash.to_numpy()
    raw=np.load(J/"indicator_selection/raw_open.npy",mmap_mode="r")
    manifest=pd.read_csv(J/"universe.csv").set_index("symbol")
    focus=["002290.SZ","688599.SH","000001.SZ","600036.SH","600734.SH","000587.SZ","600837.SH","002013.SZ","300114.SZ"]
    target={s:list(names).index(s) for s in focus}
    weights=dated_weights("history",names,target);freq=dated_weights("freq",names,target)
    refs={k:pd.read_parquet(OUT/f"{prefix}main.parquet").set_index(["symbol","rule","mode"]) for k,prefix in
          [("staged",""),("weighted","weighted_"),("freq","freq_"),("guard","guard_")]}
    begin=dates.searchsorted("2022");end=dates.searchsorted("2025-12-31",side="right")
    cases={k:0 for k in refs};maximum=0.;traceRows=[]
    for name,j in target.items():
        frames=np.column_stack([p[k][j] for k in ("open","high","low","close","volume","flags")])
        valid=frames[:,4]>0
        original=pd.read_parquet(DATA/manifest.at[name,"source"],columns=["datetime","close"]).set_index("datetime").close.reindex(dates)
        cents=(original[valid]*100).round();near=cents.rolling(20,min_periods=1).min().reindex(dates).ffill().shift().le(100).to_numpy()
        cheap=cents.reindex(dates).ffill().shift().le(100).to_numpy()
        np.testing.assert_array_equal(cents,np.rint(100*raw[j,valid]*frames[valid,3]/frames[valid,0]))
        anc=np.flatnonzero(valid&(np.cumsum(valid)>=100)&(dates>="2022"))[0]
        x=(dates,frames,index,ma,cl.nat_pre_both.to_numpy(),wash,cl.signals.to_numpy(dtype=np.uint64)&1,cheap,near,raw[j],anc,begin,end)
        for mode in (0,1,2,3,4):
            _,v,_=simulate(name,"full","staged",mode,x,weights[name],freq[name])
            peak=np.maximum.accumulate(v);draw=1-v/peak;tr=np.zeros(len(v),bool)
            live=v[max(0,anc-begin):];aver=pd.Series(live).rolling(60).mean()
            tr[max(0,anc-begin):]=((live>aver)&(live>pd.Series(live).shift(20))).to_numpy()
            sh=np.column_stack([v,draw,np.r_[0,draw[:-1]],tr])
            for family,methods in [("staged",STAGE),("weighted",["win_vol","edge_pool","risk5_vol","kelly_vol","combined_vol","new_risk"]),
                                   ("freq",F_NAMES),("guard",G_NAMES)]:
                for key in methods:
                    log=name=="002290.SZ" and mode==3 and key in ("quarter_both","risk2","risk5_vol","quota10","risk_floor")
                    row,_,trc=simulate(name,key,family,mode,x,weights[name],freq[name],sh,collect=log)
                    old=refs[family].loc[(name,key,mode)];err=max(abs(row[c]-old[c]) for c in ("nav","mdd","weight"))
                    assert err<1e-8 and abs(old.fees-row["fees"])<1e-5,(name,family,key,mode,err,old.fees,row)
                    fields=["buys","sells","adds","entries","locked"]+(["pauses","off","price_stops"] if family=="guard" else [])
                    assert all(old[c]==row[c] for c in fields),(name,key,mode,[(c,old[c],row[c]) for c in fields])
                    maximum=max(maximum,err);cases[family]+=1
                    traceRows.extend(dict(symbol=name,rule=key,day=d,action=a,stage=s,value=r) for d,a,s,r in trc)
    pd.DataFrame(traceRows).to_csv(OUT/"traced_orders.csv",index=False,encoding="utf-8-sig")
    dump(HERE/"ledger_checks.json",dict(cases=cases,maximum_nav_dd_weight_error=maximum));print(cases,maximum)


if __name__=="__main__":audit()
