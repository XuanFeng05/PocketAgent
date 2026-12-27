"""Post-selection: is the warning an accurate date? Test waiting without using previous buys."""
from checks import Samples
from core import OUT,np,pd,SPANS,dates,net_short,bit,save,summary
from quality import Adjustments
from focal import FOCUS,locations

CONDITIONS={"immediate":"提示后首个开盘","close1":"预定次日收盘","d1":"等 1 日","d2":"等 2 日","d5":"等 5 日",
   "down":"首次日收跌","losslow":"首次跌破前低","efi":"EFI2 转弱","black":"首次收阴线",
   "stall":"收在下半区","vol_down":"缩量收跌","stop_up":"没有再创新高","roll":"冲高后收在下半区"}


def day_mean(x,groups):
    a=np.asarray(x,dtype=float)
    valid=np.isfinite(a)
    ix=groups[valid]
    n=np.bincount(ix)
    sums=np.bincount(ix,weights=a[valid])
    return np.mean(sums[n>0]/n[n>0]) if len(ix) else np.nan


def conditions(a):
    # Columns t, t+1, ... . Use closes 1 to 5 after the initial alert.
    n=len(a)
    start=a[:,:5]
    current=a[:,1:6]
    lower=current["move"]<0
    weak=current["c"]<(current["l"]+current["h"])*.5
    valid=(current["op"]>0)&(current["blocked"]==0)
    prior=(start["op"]>0)
    res={key:np.full(n,d,int) for key,d in (("immediate",0),("close1",0),("d1",1),("d2",2),("d5",5))}
    for k,c in dict(down=lower,losslow=prior&(current["c"]<start["l"]),
              efi=bit(current,34)|bit(current,38),black=current["c"]<current["o"],stall=weak,
              vol_down=lower&(current["vol"]<1.),stop_up=prior&(current["h"]<=start["h"]),
              roll=prior&(current["h"]>start["h"])&weak).items():
        test=c&valid
        res[k]=np.where(test.any(1),test.argmax(axis=1)+1,-1)
    return res


def main():
    q=Samples()
    m=q.m
    actions=Adjustments(m)
    flat,t,s=locations(q,FOCUS)
    ready=np.zeros(len(m.names),int)
    first=np.zeros(len(flat),bool)
    for i,(a,b) in enumerate(zip(t,s)):
        if a>=ready[b] or (a>=m.cut and ready[b]-20<m.cut):
            first[i]=True
            ready[b]=a+20
    keep=first&((t+25)<np.where(t>=m.cut,m.end,m.cut))
    t=t[keep];s=s[keep]
    days=t[:,None]+np.arange(26)
    bars=m.bar[days,s[:,None]]
    cond=conditions(bars)
    assert list(cond)==list(CONDITIONS)
    # A price multiplier cancels from both legs unless a distribution occurred.
    factor_t=actions(days,s[:,None])
    op=bars["o"]*factor_t
    high=bars["h"]*factor_t
    close=bars["c"]*factor_t
    idx=np.arange(len(t))
    rows=[];raw=[]
    for k,lag in cond.items():
        confirmed=lag>=0
        d=np.maximum(0,lag)
        base=close[:,1] if k=="close1" else op[idx,1+d]
        for mode in ("fixed","new20"):
            end=20+d if mode=="new20" else np.full(len(d),20)
            last=close[idx,end]
            good=confirmed&(base>0)&(last>0)
            ages=np.arange(26)[None,:]
            span=(ages>d[:,None])&(ages<=end[:,None])
            valid=good&~(span&(bars["blocked"]>0)).any(axis=1)
            # Exclude the already completed first day if the order was set for its close.
            pxspan=span&(ages>1) if k=="close1" else span
            highest=np.max(np.where(pxspan,high,0.),axis=1)
            priced=np.divide(last,base,out=np.full(len(t),np.nan),where=valid)
            net=net_short(priced)
            spike=np.divide(highest,base,out=np.full(len(t),np.nan),where=valid)-1.
            if k=="immediate":reference=net.copy();ref_high=spike.copy()
            raw.append(pd.DataFrame(dict(t=t,s=s,lag=lag,key=k,mode=mode,net=net,high=spike,base=reference)))
            for p in SPANS:
                lo,hi=dates(m,p)
                selected=(t>=lo)&(t+25<hi)
                obs=selected&valid
                paired=obs&np.isfinite(reference)
                def avg(v,mask=obs):return day_mean(v[mask],t[mask])
                rows.append(dict(period=p,mode=mode,key=k,label=CONDITIONS[k],total=int(selected.sum()),
                    dates=len(np.unique(t[selected])),fired=int((selected&confirmed).sum()),n=int(obs.sum()),
                    hit_ratio=avg(confirmed,selected),days=avg(lag),net=avg(net),win=avg(net>1.e-12),
                    rise10=avg(spike>=.1-1e-12),rise20=avg(spike>=.2-1e-12),matched=int(paired.sum()),
                    ref_match=avg(reference,paired),paired_change=avg(net-reference,paired),
                    ref_rise10=avg(ref_high>=.1-1e-12,paired),
                    ref=avg(np.nan_to_num(reference),selected),with_skips=avg(np.nan_to_num(net),selected),
                    diff=avg(np.nan_to_num(net)-np.nan_to_num(reference),selected)))
    d=pd.DataFrame(rows)
    pd.concat(raw,ignore_index=True).to_parquet(OUT/"timing_events.parquet",index=False)
    save(d,"timing")
    print(d.query("period=='full' and mode=='fixed'")[["key","total","n","net","win","rise10","ref_match","with_skips","diff"]].round(4).to_string(index=False))


if __name__=="__main__":main()
