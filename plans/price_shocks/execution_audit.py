"""Separate cash/share simulator with explicit entry prices, opening priorities and intraday sell barriers."""
import numpy as np
import pandas as pd

from shocks import HERE,OUT,PRIOR,BASE,J,load,limit_ratio,calendar_mask,dump
from study import loadpan

SPEC={
 "volume5":(0,5,1.02),"volume1":(0,1,1.02),"risk20":(0,20,1.02),"fifth_close":(0,5,1.02),
 "day_limit":(0,5,1.02),"limit_proxy":(6,5,1.02),"at_close":(0,5,1.),"breakout":(4,5,1.02),
 "near5":(1,1,1.01),"near_hold5":(1,5,1.01),"near_risk":(1,20,1.01),"near_close":(1,2,1.01),
 "high_mark":(1,1,1.01),"anchored":(1,5,1.02),"thin":(2,5,1.02),"recross_risk":(4,20,1.02),
}


def sim(x,label,acct,mode,kind,terminal=None):
    f,dates,raw,ordinary,action,wash,beat,size,panics,levels,volma,bits,exits,quant,high_board,start,end,anchor,minlot,rising=x
    cash=100000.;shares=0.;peak=cash;dd=weight=0.;fee=.002 if mode in (1,4) else .001;lots=mode>=3
    past=np.flatnonzero(f[:start,4]>0)[-20:]
    cheap=list(np.rint(raw[past]*100*f[past,3]/f[past,0]).astype(int))
    buys=sells=added=0;last=f[past[-1],3] if len(past) else 0.;age=start-1-past[-1] if len(past) else 99999
    prior_raw=cheap[-1] if cheap else 0;last_hit=-100;fire=False
    role="";force=waiting=used=False;lastcloseHigh=0.;armed=-1
    through=0;spring=False;review=0.;held=0;tr=[]
    trade=kind in ("normal","intra","anchor");local=kind=="intra";season=kind.startswith("spring")
    spec=SPEC[label] if trade else (-1,0,0.);bit,horizon,cap=spec
    for t in range(start,end):
        o,h,l,c,v,flag=f[t];valid=v>0;had=shares>0;ready=t>anchor
        new=fire and ordinary[t] and ready
        today=trade and (int(bits[t])&(1<<bit))!=0
        if t>=anchor and not local:fire=bool(today and t-last_hit>10)
        if local:new=bool(today and ready and t-last_hit>10)
        if (fire if not local else new) and trade:last_hit=t
        act=action[t] if acct!="alone" else 0
        panic=acct!="alone" and ready and wash[t-1] and f[t-1,4]>0
        recovery=acct!="alone" and ready and (beat[t-1]&1) and f[t-1,4]>0
        blocks=bool(cheap and min(cheap)<=100)
        if blocks:act=min(0,act);panic=False;recovery=False
        original=act>0 or panic or recovery
        flat=mode>=2 and valid and last>0 and abs(h-l)<1e-9;up=flat and o>last*1.047;down=flat and o<last*.953
        sell=None;reason=""
        if had:
            if prior_raw and prior_raw<=100:force=True
            if role=="holiday" and act==-1:force=True
            if spring and through==2:force=True
            must=force or o<=floor or o>=ceiling
            if flag==2:sell=0.;reason="writeoff"
            elif valid and must:
                if not down:sell=o;reason="open_exit"
                elif force or o<=floor:force=True
            # Optional exits are allowed only on previously owned shares.
            if not trade and not used and valid and sell is None:
                sb=0 if label in ("close_volume","close_half","trail20","close_trail") or label.startswith("volume_") else 4 if label=="close_breakout" or label.startswith("breakout_") else -1
                signal=ordinary[t] and f[t-1,4]>0 and sb>=0 and bool(int(exits[t-1])&(1<<sb))
                if label.endswith(("_broad","_narrow")):signal=signal and ((rising[t-1]>=2/3)==label.endswith("_broad"))
                premium=label.startswith(("volume_gap","breakout_gap","volume_day","breakout_day"))
                if signal:
                    if label in ("trail20","close_trail"):
                        if t>armed:lastcloseHigh=0.
                        armed=t+19
                    elif label.endswith("_failed"):review=last
                    elif not premium:waiting=True
                if t<=armed:lastcloseHigh=max(lastcloseHigh,last)
                exitprice=None
                if waiting and not down:exitprice=o
                elif premium and signal and not down:
                    bps=int(label.split("_")[1].replace("gap","").replace("day",""))
                    lc=(prior_raw*(10000+bps)+9999)//10000;lpx=lc/100*o/raw[t]
                    if round(raw[t]*100)>=lc:exitprice=o
                    elif "_day" in label and h>lpx*(1+1e-10) and l>floor and not(h>=ceiling and ceiling<lpx*(1-1e-12)):exitprice=lpx
                elif label=="trail20" and t<=armed and not down:
                    barrier=.96*lastcloseHigh
                    if o<=barrier:exitprice=o
                    elif l<barrier*(1-1e-10) and barrier>=floor:exitprice=max(l,barrier*.997)
                elif ordinary[t] and f[t-1,4]>0 and sb<0:
                    basis={"sell9":900,"sell95half":950,"sell10":1000,"sell10half":1000,"sell10_touch":1000,
                           "sell9_loss":900,"sell9_winner":900,"sell9_gain6":900,"p99":int(quant[t])>>16,"one_tick":-1}.get(label,0)
                    target_c=(prior_raw*(120 if high_board[t] else 110)+50)//100-1 if basis==-1 else (prior_raw*(10000+basis)+9999)//10000
                    if basis and not down:
                        target=target_c/100*o/raw[t]
                        gate=label!="sell9_loss" or last<entry
                        gate&=label!="sell9_winner" or last>entry
                        gate&=label!="sell9_gain6" or target>=entry*1.06
                        raw_hi=round(100*raw[t]*h/o)
                        if gate and round(raw[t]*100)>=target_c:exitprice=o
                        elif gate and (raw_hi>target_c or (label=="sell10_touch" and raw_hi==target_c)) and l>floor and not(h>=ceiling and ceiling<target*(1-1e-12)):exitprice=target
                if exitprice is not None:
                    frac=.5 if label in ("sell95half","sell10half","close_half") or label.endswith("_half") else 1.
                    q=shares*frac
                    if lots and frac<1:
                        real=shares*o/raw[t];n=int(np.floor(real*frac/100+1e-10))
                        q=n*100*raw[t]/o if n>=minlot and real-n*100>=minlot*100-1e-6 else shares
                    val=q*exitprice;cash+=val-min(val,max(5. if lots else 0.,val*fee));shares-=q
                    sells+=1;added+=1;waiting=False;used=True
                    if shares<=1e-13:shares=0.;force=False
                    tr.append((str(dates[t].date()),"extra_exit",float(exitprice/entry-1)))
                if not used and t<=armed and ((label=="close_trail" and c<.96*lastcloseHigh) or (label=="trail20" and down and l<.96*lastcloseHigh)):waiting=True
                if not used and review>0:waiting=c<review;review=0.
            if shares>0 and sell is None and valid:
                if l<=floor:
                    if down:force=True
                    else:sell=floor;reason="stop"
                elif h>=ceiling and not down:sell=ceiling;reason="target"
                if sell is None and ((role=="holiday" and act==-2) or (role=="shock" and label in ("fifth_close","near_close") and held+1>=horizon)):
                    if down:force=True
                    else:sell=c;reason="closing_exit"
            if flag!=2 and not valid and role=="holiday" and act==-2:force=True
            if shares>0 and sell is not None:
                val=shares*sell;cash+=val-min(val,max(5. if lots else 0.,val*fee));shares=0.;force=False;sells+=1
                tr.append((str(dates[t].date()),reason,float(sell/entry-1)))
        if not had and ready and valid and not up and cash>1e-8 and not blocks and (original or (trade and new)):
            role="holiday" if act>0 else "panic" if panic else "recovery" if recovery else "shock"
            pct=1. if role=="holiday" else panics[t] if role=="panic" else size[t] if role=="recovery" else 1. if acct in ("alone","plus100") else .25 if acct=="plus25" else .5
            limit_up=(prior_raw*(120 if high_board[t] else 110)+50)//100
            px=c if act==2 else o;raw_px=raw[t]*(px/o);cap_px=raw_px
            if role=="shock":
                if local:
                    trigger=(prior_raw*105+99)//100;cap_c=int(np.floor(trigger*cap+1e-8))
                    allowed=round(raw[t]*100)<trigger and round(raw[t]*h/o*100)>cap_c and h>l
                    raw_px=raw[t]*h/o if label=="high_mark" else cap_c/100
                    cap_px=max(raw_px,limit_up/100) if label=="high_mark" else cap_c/100
                else:
                    cap_c=int(np.floor(prior_raw*cap+1e-8));cap_px=cap_c/100
                    atopen=round(raw[t]*100)<=cap_c and round(raw[t]*100)<limit_up
                    allowed=atopen or (label=="day_limit" and raw[t]*l/o<(cap_c-.01)/100 and h>l)
                    raw_px=raw[t] if atopen else cap_px
                px=raw_px*o/raw[t] if allowed else None
            if px is not None:
                budget=cash*pct;count=budget/(cap_px*(1+fee))
                if lots:
                    nb=int(count/100)
                    if nb>0 and nb*100*cap_px+max(5.,nb*100*cap_px*fee)>budget+1e-7:nb-=1
                    count=100*nb if nb>=minlot else 0.
                if count>0:
                    val=count*raw_px;cash-=val+max(5. if lots else 0.,val*fee);shares=val/px;buys+=1
                    entry=px;entered=str(dates[t].date());held=0;used=waiting=False;through=0;armed=-1;lastcloseHigh=0.;review=0.;spring=season and act==1
                    market_entry=levels[t-1];market_floor=min(levels[t-1],levels[t-2])
                    bracket=role in ("panic","recovery") or (role=="shock" and label in ("risk20","near_risk","recross_risk"))
                    floor=.92*px if bracket else -np.inf;ceiling=1.06*px if role=="panic" else 1.12*px if role=="shock" and bracket else np.inf
                    force=l<=floor
                    added+=int(role=="shock" and trade);tr.append((str(dates[t].date()),role,0.))
        if shares and valid:
            held+=1
            if role=="panic" and held>=10:force=True
            if role=="recovery" and (held>=40 or (held==20 and not(c>entry and levels[t]>volma[t]))):force=True
            if role=="shock" and label not in ("near_close","fifth_close") and held>=horizon:force=True
            if spring and held==3 and not(c>entry and levels[t]>market_entry):through=2
        if shares and role=="recovery" and levels[t]<market_floor:force=True
        if valid:
            last=c;age=0;prior_raw=round(100*raw[t]*c/o);cheap=(cheap+[prior_raw])[-20:]
        else:
            age+=1
            if flag==2:last=0.
        nav=cash+shares*(0. if mode>=2 and age>=60 else last)
        peak=max(peak,nav);dd=max(dd,1-nav/peak);weight+=(nav-cash)/nav if nav>0 else 0.
    if terminal is not None:
        terminal.update(cash=cash,shares=round(shares*last/(prior_raw/100)) if shares and prior_raw>0 else 0,
                        entry=entered if shares else "",nav=nav/1e5)
    return (nav/1e5,dd,buys,sells,added,weight/(end-start)),tr


def main():
    sy,ds,p=loadpan("all");cal=pd.read_csv(OUT/"sellcal_present.txt",sep=" ")
    begin=ds.searchsorted("2022");end=ds.searchsorted("2025-12-31",side="right");n=len(sy)
    arrays={prefix:np.memmap(OUT/f"{prefix}_present.bin",mode="r",dtype="<u4",shape=(len(ds),n)) for prefix in ("bits","anchor","intraday","quantiles")}
    raws=np.load(J/"indicator_selection/raw_open.npy",mmap_mode="r");m=cal["index"].to_numpy();ma=pd.Series(m).rolling(20,min_periods=1).mean().to_numpy()
    wash=pd.read_csv(BASE/"market.txt",sep=" ").wash.to_numpy()
    rising=pd.read_csv(BASE/"market.txt",sep=" ").rising.to_numpy()
    groups={"normal":("main",("volume5","volume1","fifth_close","risk20","day_limit","breakout","at_close","limit_proxy")),
            "intra":("intra_main",("near5","near_hold5","near_close","near_risk","high_mark")),
            "anchor":("anchor_main",("anchored","thin","recross_risk")),
            "spring":("spring_main",("base","sell9","sell10","sell95half","sell10_touch","p99","one_tick","sell9_loss","sell9_winner","close_half","close_breakout")),
            "regular":("regular_main",("base","sell10","sell9_gain6","close_volume")),
            "follow":("regular_follow_main",("base","trail20","close_trail")),
            "spring_gap":("spring_gap_main",("volume_gap0","volume_gap100","volume_gap200_half","volume_day100","volume_failed",
                                             "volume_broad","volume_narrow","breakout_gap100","breakout_failed"))}
    refs={k:pd.read_parquet(OUT/f"{file}.parquet").set_index(["symbol","rule","account","mode"]) for k,(file,_) in groups.items()}
    names=("002290.SZ","000001.SZ","600036.SH","300750.SZ","688599.SH","000587.SZ","600837.SH","002013.SZ","300114.SZ")
    errors=[];cases={k:0 for k in groups};example=[];transfers=[]
    from data import DATA
    manifest=pd.read_csv(J/"universe.csv").set_index("symbol")
    exchange=pd.read_csv(HERE.parent/"peer_confirmation/merger_check.csv").drop_duplicates("symbol").set_index("symbol")
    actions=pd.read_parquet(J/"market_actions.parquet")
    for name in names:
        j=list(sy).index(name);f=np.column_stack([p[c][j] for c in ("open","high","low","close","volume","flags")])
        anc=np.flatnonzero((ds>="2022")&(f[:,4]>0)&(np.cumsum(f[:,4]>0)>=100))[0]
        for family,(_,rules) in groups.items():
            src=arrays["intraday" if family=="intra" else "anchor" if family=="anchor" else "bits"]
            spring=family.startswith("spring");sizes=cal.l_recovery if spring else cal.allocation
            panic=cal.l_panic.to_numpy() if spring else np.full(len(ds),.5)
            x=(f,ds,raws[j],calendar_mask(ds),cal.nat_pre_both.to_numpy(),wash,cal.signals.to_numpy()&1,sizes.to_numpy(),panic,
               m,ma,src[:,j],arrays["bits"][:,j],arrays["quantiles"][:,j],limit_ratio(name,ds)>1.1,begin,end,anc,2 if name.startswith("688") else 1,rising)
            for rule in rules:
                accts=("alone","plus50") if family in ("normal","intra","anchor") else (("base",) if rule=="base" else ("exit",))
                for acct in accts:
                    for mode in (0,3,4):
                        final={}
                        r,log=sim(x,rule,acct,mode,family,final);orig=refs[family].loc[(name,rule,acct,mode)]
                        if name in exchange.index and mode==3 and family=="spring_gap" and rule=="volume_gap100" and final["shares"]>0:
                            old=exchange.loc[name];successor=old.successor;date=old.first_sale
                            affected=actions[(actions.symbol==name)&actions.date.gt(int(final["entry"].replace("-","")))&actions.date.le(int(date.replace("-","")))&actions.category.isin([1,11,12,13,14,15])]
                            assert affected.empty
                            quote=pd.read_parquet(DATA/manifest.at[successor,"source"]).set_index("datetime").loc[date]
                            assert quote.volume>0 and quote.high>quote.low
                            allot=int(round(old.ratio*10000))*final["shares"];floor_n=allot//10000;ceil_n=(allot+9999)//10000
                            net=lambda shares:(final["cash"]+shares*quote.open-max(5.,shares*quote.open*.001))/1e5-1
                            transfers.append(dict(old=name,successor=successor,bought=final["entry"],issued_low=floor_n,issued_high=ceil_n,
                                first_sale=date,archived=r[0]-1,first_open_low=net(floor_n),first_open_high=net(ceil_n)))
                        err=max(abs(orig.nav-r[0]),abs(orig.mdd-r[1]),abs(orig.weight-r[5]))
                        assert err<1e-8 and tuple(r[2:5])==(orig.buys,orig.sells,orig.added),(name,family,rule,acct,mode,err,r,orig.to_dict())
                        errors.append(err);cases[family]+=1
                        if name=="002290.SZ" and rule in ("volume5","close_breakout") and mode==3 and acct in ("alone","exit"):
                            example.extend(dict(rule=rule,account=acct,day=d,action=a,net_return=g) for d,a,g in log)
    pd.DataFrame(example).to_csv(OUT/"example_trace.csv",index=False,encoding="utf-8-sig")
    assert len(transfers)==3
    pd.DataFrame(transfers).to_csv(HERE/"transfers.csv",index=False,encoding="utf-8-sig")
    dump(HERE/"ledger_checks.json",dict(cases=cases,max_error=max(errors)));print(cases,max(errors))


if __name__=="__main__":main()
