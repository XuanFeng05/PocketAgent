"""Independent prior-data validation and event-specific execution edge cases."""
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import pandas as pd
from study_stage import HERE,OUT,PRIOR,BASE,PREVIOUS,J,EXE,dump
from staged_audit import simulate
from past_event import load,KINDS,NAMES
from cluster_checks import NAMES as GROUP_NAMES
from spring_review import PLANS as SPRING_PLANS
from study import loadpan
from data import DATA


def shares_inputs():
    names,dates,p=loadpan("all");day=pd.read_csv(PRIOR/"failure_present.txt",sep=" ");market=day["index"].to_numpy()
    raw=np.load(J/"indicator_selection/raw_open.npy",mmap_mode="r");wash=pd.read_csv(BASE/"market.txt",sep=" ").wash.to_numpy()
    ma=pd.Series(market).rolling(20,min_periods=1).mean().to_numpy()
    flags=pd.read_csv(OUT/"history_present.txt",sep=" ")["flags"]
    events=[(t,k) for t,mask in enumerate(flags) for k in range(5) if mask&(1<<k)]
    maps={}
    for family,prefix,cols in [("spring","spring",SPRING_PLANS),("cluster","cls",GROUP_NAMES)]:
        tape=np.fromfile(OUT/f"{prefix}_present.bin",dtype="<u2").reshape(len(events),len(cols))
        maps[family]={col:dict(zip(events,tape[:,i]/1e4)) for i,col in enumerate(cols)}
    manifest=pd.read_csv(J/"universe.csv").set_index("symbol");cases=0;err=0.;transfers=[]
    records=pd.read_csv(HERE.parent/"peer_confirmation/merger_check.csv").drop_duplicates("symbol").set_index("symbol")
    source={k:pd.read_parquet(OUT/f"{prefix}_main.parquet").set_index(["symbol","rule","mode"]) for k,prefix in [("spring","spring"),("cluster","cls")]}
    focus=["002290.SZ","000001.SZ","600036.SH","688599.SH","000587.SZ","600837.SH","002013.SZ","300114.SZ"]
    for name in focus:
        j=list(names).index(name);f=np.column_stack([p[k][j] for k in ("open","high","low","close","volume","flags")]);ok=f[:,4]>0
        a=dates.searchsorted("2022");b=dates.searchsorted("2025-12-31",side="right")
        anc=np.flatnonzero((np.cumsum(ok)>=100)&ok&(dates>="2022"))[0]
        real=pd.read_parquet(DATA/manifest.at[name,"source"],columns=["datetime","close"]).set_index("datetime").close.reindex(dates)
        cents=(real[ok]*100).round();cheap=cents.reindex(dates).ffill().shift().le(100).to_numpy()
        recent=cents.rolling(20,min_periods=1).min().reindex(dates).ffill().shift().le(100).to_numpy()
        x=(dates,f,market,ma,day.nat_pre_both.to_numpy(),wash,day.signals.to_numpy()&1,cheap,recent,raw[j],anc,a,b)
        for family,keys in [("spring",("full","c_half","l_threeq","l_stop","l_third","l_market","l_stock","l_exit","l_partial","l_stop_exit","l_stop_partial")),
                            ("cluster",("cluster126","separate","reset_high","reset_rally","loss_condition","reverse_separate"))]:
            for key in keys:
                for mode in range(5):
                    row,path,trace=simulate(name,key,family,mode,x,{}, {},collect=True,shared=maps[family][key])
                    ref=source[family].loc[(name,key,mode)]
                    diff=max(abs(row[c]-ref[c]) for c in ("nav","mdd","weight"))
                    assert diff<1e-8 and abs(ref.fees-row["fees"])<1e-5 and row["buys"]==ref.buys and row["sells"]==ref.sells,(name,key,mode,diff,row,ref.to_dict())
                    err=max(err,diff);cases+=1
                    if key in ("cluster126","loss_condition","l_exit") and mode==3 and name in records.index and ref.buys>ref.sells:
                        # No partial sales for these three methods. The last original-code lot is still held.
                        assert trace and trace[-1][1]!="卖出"
                        last=trace[-1];entered=dates.get_loc(last[0]);r=records.loc[name]
                        cash_before=path[entered-a-1] if entered>a else 100000.
                        spent=cash_before*last[3];close_entry=day.nat_pre_both[entered]==2 and last[1]=="holiday"
                        px=raw[j,entered]*(f[entered,3]/f[entered,0] if close_entry else 1.)
                        count=round(spent/(1.001*px))
                        assert count%100==0 and abs(spent-count*px-max(5.,.001*count*px))<1e-4
                        actions=pd.read_parquet(J/"market_actions.parquet")
                        assert actions[(actions.symbol==name)&actions.date.gt(int(last[0].replace("-","")))&actions.date.le(int(r.first_sale.replace("-","")))&actions.category.isin([1,11,12,13,14,15])].empty
                        q=pd.read_parquet(DATA/manifest.at[r.successor,"source"]).set_index("datetime").loc[r.first_sale]
                        assert q.volume>0 and q.high>q.low
                        scaled=count*int(round(r.ratio*10000));n0=scaled//10000;n1=(scaled+9999)//10000
                        gross=lambda n:(cash_before-spent+n*q.open-max(5.,n*q.open*.001))/1e5-1
                        transfers.append(dict(rule=key,old=name,successor=r.successor,bought=last[0],shares=count,issued_low=n0,issued_high=n1,
                                        modeled=ref.nav-1,first_available=r.first_sale,alternative_low=gross(n0),alternative_high=gross(n1)))
    pd.DataFrame(transfers).to_csv(HERE/"transfer_sensitivity.csv",index=False,encoding="utf-8-sig")
    return cases,err


def history_checks():
    names,dates,p=load(BASE/"lifetime")
    s=pd.read_csv(PRIOR/"failure_lifetime.txt",sep=" ");m=pd.read_csv(OUT/"history_lifetime.txt",sep=" ")["flags"]
    events=[(t,k) for t,mask in enumerate(m) for k in range(5) if mask&(1<<k)]
    tape=np.memmap(OUT/"history_lifetime.bin",mode="r",dtype="<u2",shape=(len(events),len(names),len(NAMES)))
    h=pd.read_csv(HERE/"event_history.csv",parse_dates=["entry","mature"])
    assert (dates.get_indexer(h.mature)-dates.get_indexer(h.entry)==60).all()
    checks=0;maxerr=0.
    for num in np.linspace(10,len(events)-1,21,dtype=int):
        t,k=events[num];v=np.full(len(names),np.nan)
        for j in np.flatnonzero(p["volume"][:,t-1]>0):
            obs=np.flatnonzero(p["volume"][j,:t]>0)
            if len(obs)>=100:
                x=p["close"][j,obs[-61:]];v[j]=np.std(np.diff(x)/x[:-1],ddof=1)
        eligible=np.flatnonzero(np.isfinite(v));order=eligible[np.lexsort((names[eligible],v[eligible]))]
        bins=np.full(len(names),-1);bins[order]=np.arange(len(order))*3//len(order)
        for group in (0,1,2):
            js=np.flatnonzero(bins==group)
            if not len(js):continue
            history=h[(h.kind==KINDS[k])&(h.group==group+1)&(h.mature<=dates[t-1])].sort_values("entry").tail(8)
            plan=.5 if k==3 else 1.
            if len(history)<4:win=edge=risk=plan*.5
            else:
                win=plan*(1 if history.win.mean()>=.55 else .5 if history.win.mean()>=.45 else 0)
                av=history["median"].mean();edge=plan*(1 if av>history["median"].sem() else .5 if av>0 else 0)
                risk=min(plan,.05/max(1e-12,history.q80_dd.median()))
            for col,x in [("win_vol",win),("edge_vol",edge),("risk5_vol",risk)]:
                diff=np.max(abs(tape[num,js,NAMES.index(col)]/10000.-x));assert diff<=5.000001e-5,(dates[t],k,group,col,diff)
                maxerr=max(maxerr,diff);checks+=len(js)
    return checks,maxerr


def synthetic():
    days=pd.bdate_range("2019-01-01",periods=111)
    bars=np.tile([100.,101.,99.,100.,1.],(len(days),1))
    bars[101]=[100.,105.,99.,104.,1.];bars[102]=[104.,105.,90.,91.,1.]
    bars[103]=[0,0,0,0,0];bars[104]=[80,80,80,80,1];bars[105]=[70,75,69,72,1]
    level=np.ones(len(days));level[101:]=1.02
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        f=Path(tmp);(f/"names.txt").write_text("000001.SZ\n");bars.astype("<f8").tofile(f/"bars.bin");bars[:,0].astype("<f8").tofile(f/"raw.bin")
        climate=pd.DataFrame(np.zeros((len(days),12),int));climate.insert(0,"date",days.strftime("%Y-%m-%d"));climate.to_csv(f/"market",index=False,sep=" ")
        mask=np.zeros(len(days),int);mask[100]=1
        pd.DataFrame(dict(date=days.strftime("%Y-%m-%d"),action=0,signal=mask,level=level)).to_csv(f/"signals",sep=" ",index=False)
        subprocess.run([str(EXE),str(f),str(f/"market"),str(f/"signals"),str(f/"raw.bin"),str(days[99].date()),str(days[-1].date()),
                        str(f/"out"),str(f/"episodes"),"100000","none"],check=True)
        d=pd.read_csv(f/"out").set_index(["rule","mode"])
        maximum=0.;checks=0
        for mode in range(5):
            fee=.002 if mode in (1,4) else .001;lots=mode>=3
            first=(200 if lots else 25000/(100*(1+fee)));left=100000-first*100-max(5. if lots else 0.,first*100*fee)
            second=(int(left/(104*100*(1+fee)))*100 if lots else left/(104*(1+fee)))
            left-=second*104+max(5. if lots else 0.,second*104*fee)
            # Old shares were sellable at 92 that afternoon. New shares exit at
            # the 80 open except under locked-down stress, when the next quote is 70.
            for rule,initial_stop in [("quarter_both",92.),("breakeven",100.)]:
                second_exit=70. if mode>=2 else 80.
                amount=left+first*initial_stop-max(5. if lots else 0.,first*initial_stop*fee)+second*second_exit-max(5. if lots else 0.,second*second_exit*fee)
                row=d.loc[(rule,mode)];err=abs(row.nav-amount/1e5)
                assert err<1e-10 and (row.buys,row.sells,row.adds,row.locked)==(2,2,1,1),(rule,mode,row,amount)
                maximum=max(maximum,err);checks+=1
    return checks,maximum


def main():
    a,e=shares_inputs();b,f=history_checks();c,g=synthetic()
    dump(HERE/"extra_checks.json",dict(cluster_and_spring_accounts=a,account_error=e,asof_weight_values=b,weight_rounding_max=f,
              locked_new_tranche_cases=c,synthetic_max_error=g));print(a,b,c,e,f,g)


if __name__=="__main__":main()
