"""Form prior-volatility cohorts and score each market opportunity only after a fixed observation delay."""
from collections import defaultdict
import numpy as np
import pandas as pd
from study_stage import HERE,OUT,PRIOR,PREVIOUS,BASE,PERIODS,sources,dump
from old_data import load

NAMES=["full","half_all","win_pool","win_vol","win_random","edge_pool","edge_vol","edge_random",
       "risk5_pool","risk5_vol","risk8_pool","risk8_vol","kelly_pool","kelly_vol","combined_pool","combined_vol",
       "new_edge","new_risk","new_combined","old_edge","old_risk","old_combined"]
KINDS=("spring_pre","spring_post","national","panic","recovery")


def dates_for(stage):
    folder,climate,clock=sources(stage)
    m=pd.read_csv(climate/"market.txt",sep=" ")
    s=pd.read_csv(PRIOR/f"failure_{clock}.txt",sep=" ")
    assert m.date.equals(s.date)
    ds=pd.DatetimeIndex(pd.to_datetime(s.date))
    action=s.nat_pre_both.to_numpy()
    holiday=np.where(action==1,1,np.where(action==2,np.where(ds.month<4,0,2),-1))
    panic=np.r_[False,m.wash.to_numpy(bool)[:-1]]
    rec=np.r_[False,(s.signals.to_numpy(np.uint64)[:-1]&1).astype(bool)]
    flags=np.column_stack([holiday==0,holiday==1,holiday==2,panic,rec])
    return ds,flags


def antecedents(names,ds,p,idx,raw):
    pos=idx-1
    vol=np.full((len(idx),len(names)),np.nan,np.float32)
    prev_raw=np.zeros((len(idx),len(names)),bool)
    # All late price warnings are represented per day, including days with a suspension.
    low=np.lib.format.open_memmap(OUT/"price_low.npy",mode="w+",dtype=np.bool_,shape=p["close"].shape)
    for j in range(len(names)):
        ix=np.flatnonzero(p["volume"][j]>0)
        s=pd.Series(p["close"][j,ix],index=ix)
        std=s.pct_change(fill_method=None).rolling(60).std()
        std.iloc[:99]=np.nan;vol[:,j]=std.reindex(pos).to_numpy()
        cents=pd.Series(np.rint(raw[ix,j]*100*p["close"][j,ix]/p["open"][j,ix]),index=ix)
        low[j]=(cents.reindex(range(len(ds))).ffill()<=100).to_numpy()
        prev_raw[:,j]=(cents.rolling(20,min_periods=1).min().reindex(pos,method="ffill")<=100).to_numpy() if len(ix) else False
    low.flush()
    buckets=np.full(vol.shape,-1,np.int8);placebo=buckets.copy()
    for i,t in enumerate(idx):
        elig=np.flatnonzero(np.isfinite(vol[i]))
        if len(elig)<3:continue
        order=elig[np.lexsort((names[elig],vol[i,elig]))]
        rng=np.random.default_rng([77501,ds[t-1].year])
        keys=rng.random(len(names));rnd=elig[np.argsort(keys[elig],kind="stable")]
        group=np.arange(len(elig))*3//len(elig)
        buckets[i,order]=group;placebo[i,rnd]=group
    return low,prev_raw,buckets,placebo


def event_book(t,kind,eligible,forbidden,p,level,ma,act,low,stop_day):
    # Separate trade on each eligible name; all share a single point-in-time cutoff.
    j=np.flatnonzero(eligible);n=len(j)
    if not n:return j,np.array([]),np.array([]),np.array([],bool)
    fee=.001
    ended=min(t+60,stop_day);initial_open=p["open"][j,t];c=p["close"][j,t]
    acceptable=(p["volume"][j,t]>0)&~forbidden[j]
    flat=acceptable&(abs(p["high"][j,t]-p["low"][j,t])<1e-9)
    acceptable&=~(flat&(initial_open>1.047*p["close"][j,t-1]))
    cost=np.where(acceptable,c if kind in (0,2) else initial_open,1.)
    cash=np.where(acceptable,0.,1.);q=np.where(acceptable,1/(cost*(1+fee)),0.)
    terminal=next((d for d in range(t+1,min(len(act),t+70)) if act[d]<0),None) if kind<=2 else None
    if kind<=2 and terminal is None:terminal=len(act)
    forced=np.zeros(n,bool);age=np.zeros(n,int);held=np.zeros(n,int);mark=p["close"][j,t-1].copy()
    peak=np.ones(n);dd=np.zeros(n);mkt_floor=min(level[t-1],level[t-2])
    for d in range(t,ended+1):
        op=p["open"][j,d];hi=p["high"][j,d];lo=p["low"][j,d];cl=p["close"][j,d]
        ok=p["volume"][j,d]>0;special=p["flags"][j,d]==2
        down=ok&(abs(hi-lo)<1e-9)&(mark>0)&(op<.953*mark)
        if d>t:
            forced|=(q>0)&low[j,d-1]
            if kind<=2 and d==terminal and act[d]==-1:forced|=q>0
            price=np.full(n,np.nan);price[special]=0.
            open_sale=forced.copy()
            if kind>=3:open_sale|=op<=cost*.92
            if kind==3:open_sale|=op>=cost*1.06
            sellable=ok&~down&~special
            price[sellable&open_sale]=op[sellable&open_sale]
            if kind>=3:
                stop=(lo<=cost*.92)&~open_sale;price[sellable&stop]=.92*cost[sellable&stop]
                forced|=down&((op<=cost*.92)|stop)
                if kind==3:
                    take=sellable&~open_sale&~stop&(hi>=cost*1.06);price[take]=1.06*cost[take]
            if kind<=2 and d==terminal and act[d]==-2:
                at_close=sellable&np.isnan(price);price[at_close]=cl[at_close];forced|=(q>0)&~sellable
            sell=(q>0)&np.isfinite(price)
            cash[sell]+=q[sell]*price[sell]*(1-fee);q[sell]=0
        else:
            if kind>=3:forced|=acceptable&(lo<=cost*.92)
        held+=(q>0)&ok
        if kind==3:forced|=held>=10
        if kind==4:
            forced|=(held>=40)|((held==20)&ok&~((cl>cost)&(level[d]>ma[d])))|(level[d]<mkt_floor)
        mark=np.where(ok,cl,np.where(special,0.,mark));age=np.where(ok,0,age+1)
        val=cash+q*np.where(age>=60,0.,mark);peak=np.maximum(peak,val);dd=np.maximum(dd,1-val/peak)
        if np.all(q==0):break
    return j,val-1,dd,acceptable


def stats(net,drawdown):
    if len(net)<30:return None
    return np.array([np.median(net),np.mean(net>1e-10),np.mean(net),np.mean(np.square(net)),np.quantile(drawdown,.80)])


def proposals(hist,base):
    if len(hist)<4:return np.full(6,base*.5)
    a=np.stack(hist[-8:]);med,win,mean,squares=a[:,:4].mean(axis=0)
    risk=np.median(a[:,4]);edge=base*(1. if med>a[:,0].std(ddof=1)/np.sqrt(len(a)) else .5 if med>0 else 0.)
    limit=lambda x:min(base,x/max(1e-12,risk))
    kelly=min(base,max(0.,.25*mean/max(1e-12,squares)))
    return np.array([base*(1. if win>=.55 else .5 if win>=.45 else 0.),edge,limit(.05),limit(.08),kelly,min(edge,limit(.05))])


def weights(kind,true,rnd,history):
    base=.5 if kind==3 else 1.
    fixed=proposals(history[(kind,0)],base)
    true_c=np.stack([proposals(history[(kind,i+1)],base) for i in range(3)]+[fixed])
    rnd_c=np.stack([proposals(history[(kind,i+4)],base) for i in range(3)]+[fixed])
    a=true_c[true];b=rnd_c[rnd];n=len(true)
    F=lambda x:np.full(n,x)
    cols=[F(base),F(.5*base),F(fixed[0]),a[:,0],b[:,0],F(fixed[1]),a[:,1],b[:,1],
          F(fixed[2]),a[:,2],F(fixed[3]),a[:,3],F(fixed[4]),a[:,4],F(fixed[5]),a[:,5]]
    for isnew in (True,False):
        for c in (1,2,5):cols.append(a[:,c] if (kind==4)==isnew else F(base))
    return np.rint(np.stack(cols,axis=1)*10000).astype("<u2")


def main():
    names,ds,p=load(BASE/"lifetime");look={k:i for i,k in enumerate(ds)}
    parts={};needed=set();official=set()
    for stage in ("main","old","reserved","lifetime"):
        days,flags=dates_for(stage);f,_,clock=sources(stage)
        ids=pd.Index(names).get_indexer((f/"names.txt").read_text().split());assert ids.min()>=0
        parts[clock]=(days,flags,ids)
        for a,k in zip(*np.where(flags)):
            t=look[days[a]]
            if t>=2:needed.add((t,k))
            if stage=="lifetime" and t>=2:official.add((t,k))
    ind=np.array(sorted({t for t,_ in needed}));pos=dict(zip(ind,range(len(ind))))
    raw=np.memmap(PREVIOUS/"raw_lifetime.bin",dtype="<f8",mode="r",shape=(len(ds),len(names)))
    low,cheap,buckets,random=antecedents(names,ds,p,ind,raw)
    sched=pd.read_csv(PRIOR/"failure_lifetime.txt",sep=" ");act=sched.nat_pre_both.to_numpy()
    level=sched["index"].to_numpy();ma=pd.Series(level).rolling(20,min_periods=1).mean().to_numpy()
    dest={k:(OUT/f"history_{k}.bin").open("wb") for k in parts}
    # Runtimes read the consecutive records for each dated opportunity in market order.
    hist=defaultdict(list);pending=[];records=[];gates=[]
    try:
        for t,k in sorted(needed):
            while pending and pending[0][0]<t:
                matured,kind,values=pending.pop(0)
                for group,value in values:
                    hist[(kind,group)].append(value)
            i=pos[t];sizes=weights(k,buckets[i],random[i],hist)
            for clock,(days,flags,ids) in parts.items():
                d=days.get_indexer([ds[t]])[0]
                if d>=0 and flags[d,k]:sizes[ids].tofile(dest[clock])
            g=buckets[i];available=g>=0
            for z in range(4):
                use=available if z==0 else g==z-1
                if np.any(use):
                    gates.append(dict(entry=str(ds[t].date()),kind=KINDS[k],group=z,prior_mature=len(hist[(k,z)]),
                                      win_weight=np.mean(sizes[use,3])/10000,edge_weight=np.mean(sizes[use,6])/10000,
                                      risk_weight=np.mean(sizes[use,9])/10000,kelly_weight=np.mean(sizes[use,13])/10000))
            if (t,k) not in official or t+60>=len(ds):continue
            j,net,dd,bought=event_book(t,k,available,cheap[i],p,level,ma,act,low,len(ds)-1)
            values=[]
            for group in range(7):
                x=np.ones(len(j),bool) if group==0 else (g[j]==group-1) if group<=3 else random[i,j]==group-4
                value=stats(net[x],dd[x])
                if value is None:continue
                values.append((group,value))
                records.append(dict(entry=str(ds[t].date()),mature=str(ds[t+60].date()),kind=KINDS[k],group=group,n=x.sum(),buys=bought[x].sum(),
                            median=value[0],win=value[1],mean=value[2],mean_square=value[3],q80_dd=value[4]))
            pending.append((t+60,k,values))
    finally:
        for file in dest.values():file.close()
    pd.DataFrame(records).to_csv(HERE/"event_history.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(gates).to_csv(HERE/"weight_dates.csv",index=False,encoding="utf-8-sig")
    for clock,(days,flags,ids) in parts.items():
        with (OUT/f"history_{clock}.txt").open("w",encoding="utf-8") as f:
            print("date flags",file=f)
            for day,b in zip(days,flags):print(str(day.date()),sum(1<<h for h in np.flatnonzero(b)) if look[day]>=2 else 0,file=f)
        expect=sum(flags[j].sum() for j,d in enumerate(days) if look[d]>=2)*len(ids)*len(NAMES)*2
        assert (OUT/f"history_{clock}.bin").stat().st_size==expect
    print("Dated opportunities",len(official),"allocated scenario rows",len(records),flush=True)


if __name__=="__main__":main()
