"""Audit formation-date ranking, individual close signals, shadow trading and optimistic exit bounds."""
import numpy as np
import pandas as pd

from peer_data import HERE,OUT,BASE,PREVIOUS,dump,load
from study import loadpan
from gap_stress import run_calendar,source_for

RULES={"lag":(0,10),"sync":(1,20),"medium_lag":(5,40),"medium_sync":(6,40),"lag_turn":(2,10),
       "lag_strong":(3,10),"lag20":(0,20),"sync_high":(4,20),"medium60":(6,60),"medium_fade":(6,60),
       "random_lag":(7,10),"random_sync":(8,20),"random_medium_lag":(9,40),"random_medium_sync":(10,40)}


def ranking_and_signals():
    names,ds,p=load(BASE/"lifetime")
    climate=pd.read_csv(BASE/"lifetime/market.txt",sep=" ")
    mr=climate.ew_return.to_numpy()
    tape=np.load(OUT/"signals.npy",mmap_mode="r")
    archive=np.load(OUT/"groups.npz")
    quarters=ds.to_period("Q");jindex=np.arange(len(names))[:,None]
    membership=0
    for q in quarters.unique():
        group=archive[str(q.ordinal)+"p"];placebo=archive[str(q.ordinal)+"r"]
        assert not (group==jindex).any() and not (placebo==jindex).any()
        np.testing.assert_array_equal((group>=0).sum(1),(placebo>=0).sum(1))
        used=group>=0;membership+=used.sum()
        for column in range(8):
            a=group[:,column,None];b=placebo[:,column,None]
            assert not ((a>=0)&(a==placebo)).any()
            assert not ((a>=0)&(a==group[:,column+1:])).any()
            assert not ((b>=0)&(b==placebo[:,column+1:])).any()
    checks=0;max_corr=0.;rng=np.random.default_rng(81)
    for stamp in ("1998Q2","2008Q3","2015Q2","2022Q1","2024Q4","2026Q3"):
        quarter=pd.Period(stamp,freq="Q");a=np.flatnonzero(quarters==quarter)[0]
        cs=p["close"][:,a-127:a];vol=p["volume"][:,a-127:a]
        ok=(vol[:,1:]>0)&(vol[:,:-1]>0)
        raw=np.where(ok,np.log(cs[:,1:]/cs[:,:-1])-np.log1p(mr[a-126:a]),np.nan)
        ids=np.flatnonzero((ok.sum(1)>=110)&ok[:,-1]);x=raw[ids]
        x=np.nan_to_num(x-np.nanmean(x,axis=1)[:,None]);length=np.linalg.norm(x,axis=1)
        good=length>1e-12;x=x[good]/length[good,None];ids=ids[good]
        group=archive[str(quarter.ordinal)+"p"];quality=archive[str(quarter.ordinal)+"s"]
        for row in rng.choice(len(ids),min(len(ids),24),replace=False):
            scores=np.sum(x*x[row],axis=1);scores[row]=-np.inf
            keep=np.argsort(-scores,kind="stable")[:8];keep=keep[scores[keep]>=.30]
            recorded=group[ids[row]];recorded=recorded[recorded>=0]
            np.testing.assert_array_equal(recorded,ids[keep])
            if len(keep):max_corr=max(max_corr,np.max(abs(quality[ids[row],:len(keep)]-scores[keep])))
            checks+=1
    # Independently rebuild individual signals from raw endpoints; test real trades and unrelated stock dates.
    log=pd.read_csv(OUT/"trades_main.csv",usecols=["symbol","signal"])
    idx=pd.Index(names)
    points=[(idx.get_loc(row.symbol),ds.get_loc(row.signal)) for row in log.sample(120,random_state=46).itertuples()]
    points.extend(zip(rng.integers(len(names),size=160),rng.integers(ds.searchsorted("2000"),len(ds),size=160)))
    for j,t in points:
        q=quarters[t].ordinal
        def ret(i,k):
            if not (p["volume"][i,t-k:t+1]>0).all():return np.nan
            return p["close"][i,t]/p["close"][i,t-k]/np.prod(1+mr[t-k+1:t+1])-1
        r5=ret(j,5);r20=ret(j,20);v=p["volume"][j,:t+1]
        ix=np.flatnonzero(v>0)[-61:];valid=v[-1]>0
        c=p["close"][j,t]
        high=valid and len(ix)>=21 and c>max(p["high"][j,ix[-21:-1]])
        near=valid and len(ix)>=60 and c>=.90*max(p["high"][j,ix[-60:]])
        below=valid and len(ix)>=10 and c<np.mean(p["close"][j,ix[-10:]])
        bounce=valid and v[-2]>0 and c>p["close"][j,t-1] and c/p["close"][j,t-1]>1+mr[t]
        want=0
        for rand in (False,True):
            peers=archive[str(q)+("r" if rand else "p")][j];peers=peers[peers>=0]
            def stats(k):
                r=np.array([ret(i,k) for i in peers]);r=r[np.isfinite(r)]
                return (np.median(r),np.mean(r>0)) if len(r)>=5 else (np.nan,0)
            m5,b5=stats(5);m20,b20=stats(20)
            burst=m5>=.04 and b5>=.7;surge=m20>=.08 and b20>=.7
            lag=burst and -.04<=r5<=.01;sync=burst and r5>=.03
            lag20=surge and -.08<=r20<=.02;sync20=surge and near and r5>0 and np.isfinite(r20)
            strong=len(peers)>0 and np.nanmean(archive[str(q)+"s"][j])>=.45
            bits=({7:lag,8:sync,9:lag20,10:sync20} if rand else
                  {0:lag,1:sync,2:lag and bounce,3:lag and strong,4:sync and high,5:lag20,6:sync20,11:m5<=0 and below})
            want|=sum(1<<bit for bit,active in bits.items() if active)
        assert want==int(tape[j,t]),(names[j],ds[t],want,tape[j,t])
    return dict(ranked_prefix_cases=checks,all_peer_links=int(membership),max_similarity_error=float(max_corr),signal_words=len(points))


def accounts(family="up"):
    names,ds,p=loadpan("all")
    tape=np.memmap(OUT/("sale_present.bin" if family=="sale" else "signals_present.bin"),mode="r",dtype="<u2",shape=(len(ds),len(names)))
    days=ds.strftime("%m-%d").to_numpy()
    normal=~(((days>="01-15")&(days<="03-15"))|((days>="09-20")&(days<="10-20")))
    wash=pd.read_csv(BASE/"market.txt",sep=" ").wash.to_numpy()
    holiday=pd.read_csv(PREVIOUS/"before_present.txt",sep=" ").nat_pre_both.to_numpy()
    file={"up":"main","sale":"sale_main","exits":"exits_main"}[family]
    ref=pd.read_parquet(OUT/f"{file}.parquet").set_index(["symbol","rule","mode","account"])
    specs={r:(bit,h,0.,0.,False) for r,(bit,h) in RULES.items()}
    if family=="sale":
        specs={r:(bit,10,.06,.08,False) for bit,r in enumerate(("shock","drop","resilient","recover","severe","absolute","slow_drop","slow_recover","random_shock","random_recover","random_slow"))}
        specs.update(shock5=(0,5,0,0,False),shock10=(0,10,0,0,False),shock_wide=(0,20,.10,.08,False),
                     drop_wide=(1,20,.10,.08,False),recover_wide=(3,20,.10,.08,False))
    if family=="exits":
        specs={r:(1,20,tp,sl,bid) for r,tp,sl,bid in (("sync_original",0,0,False),("sync_take3",.03,0,False),
               ("sync_take6",.06,0,False),("sync_take10",.10,0,False),("sync_take3_bid",.03,0,True),
               ("sync_take6_bid",.06,0,True),("sync_target_stop",.06,.05,False),("sync_extended_stop",.10,.08,False))}
    names_to_check=["002290.SZ","688599.SH","000001.SZ","600734.SH","600036.SH","300750.SZ"]
    target=pd.Index(names).get_indexer(names_to_check);assert target.min()>=0
    inp=source_for("main");subset=(names[target],ds,{k:v[target] for k,v in p.items()},inp[3][target],inp[4],inp[5],inp[6][target])
    seasonal={mode:run_calendar(subset,"2022","2025-12-31",holiday,mode)[0] for mode in range(3)}
    a=ds.searchsorted("2022");b=ds.searchsorted("2025-12-31",side="right");cases=0;err=0.
    for i,j in enumerate(target):
        bar=np.column_stack([p[k][j,a:b] for k in ("open","high","low","close","volume","flags")])
        t0=np.flatnonzero((p["volume"][j]>0)&(np.cumsum(p["volume"][j]>0)>=100)&(ds>="2022"))[0]
        for rule,(bit,days_held,tp,sl,bid) in specs.items():
            signal=np.zeros(b-a,bool);last=-100
            for t in range(t0,b-1):
                if normal[t] and bar[t-a,4]>0 and (tape[t,j] & (1<<bit)) and t-last>10:
                    last=t;signal[t+1-a]=normal[t+1]
            for mode in range(3):
                fee=.002 if mode==1 else .001
                for rotation in (False,True):
                    cash=1.;qty=0.;forced=False;panic=False;held=0;buys=0;mark=0.;stale=99999;nav=[]
                    for k,(o,h,l,c,v,cut) in enumerate(bar):
                        t=a+k;valid=v>0;was=qty>0
                        flat=mode==2 and valid and mark>0 and abs(h-l)<1e-9
                        up=flat and o>mark*1.047;down=flat and o<mark*.953;price=None
                        if was:
                            if cut==2:price=0.
                            elif valid:
                                loss=.08 if panic else sl;profit=.06 if panic else tp
                                stop=entry*(1-loss) if loss else -np.inf
                                take=entry*(1+profit) if profit else np.inf
                                touch=h>take*(1+1e-10) if family=="exits" and not panic else h>=take
                                if forced or o<=stop or o>=take:
                                    if not down:price=o
                                    elif o<=stop:forced=True
                                elif l<=stop:
                                    if down:forced=True
                                    else:price=stop
                                elif touch and not down:price=take
                        if price is not None:cash=qty*price*(1-fee);qty=0.;forced=False
                        if t>t0 and not was and valid and not up and cash>0:
                            old=rotation and wash[t-1] and p["volume"][j,t-1]>0
                            limit=mark*.985
                            if old or (signal[k] and (not bid or o<=limit or l<limit*(1-1e-10))):
                                entry=o if old or not bid else min(o,limit)
                                qty=cash/(entry*(1+fee));cash=0.;held=0;buys+=1
                                panic=bool(old);loss=.08 if panic else sl;forced=bool(loss) and l<=entry*(1-loss)
                        if qty and valid:
                            held+=1;forced|=held>=(10 if panic else days_held)
                            if not panic and rule=="medium_fade" and (tape[t,j] & (1<<11)):forced=True
                        if valid:mark=c;stale=0
                        else:
                            stale+=1
                            if cut==2:mark=0.
                        nav.append(cash+qty*(0. if mode==2 and stale>=60 else mark))
                    nav=np.array(nav)
                    row=ref.loc[(names[j],rule,mode,"rotated" if rotation else "alone")]
                    if rotation:nav=.5*(nav+seasonal[mode][:,i])
                    else:assert buys==row.buys
                    dd=(1-nav/np.maximum.accumulate(np.r_[1.,nav])[1:]).max()
                    difference=max(abs(nav[-1]-row.nav),abs(dd-row.mdd));err=max(err,difference)
                    assert difference<2e-6,(names[j],rule,mode,difference)
                    cases+=1
    return dict(independent_stock_accounts=cases,max_nav_or_drawdown_error=err)


if __name__=="__main__":
    result=ranking_and_signals();result.update(accounts());dump(HERE/"independent.json",result);print(result)
