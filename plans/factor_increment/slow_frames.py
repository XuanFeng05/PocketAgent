"""Completed higher-timeframe conditions. No current partial week or month can contribute."""
from increment_data import *
from efi_data import state


def context(days,tf):
    group,unique=pd.factorize(days.to_period(tf),sort=False)
    last=np.cumsum(np.bincount(group))-1
    ok=(unique.start_time>=days[0])&(unique.end_time.normalize()<=days[-1])
    return group,last,ok,np.bincount(group)


def time_fields(t,c,v,calendar):
    group,last,valid,length=calendar
    codes=group[t]
    periods,where,count=np.unique(codes,return_index=True,return_counts=True)
    done=valid[periods]
    available=last[periods[done]]
    price=c[where+count-1][done]
    size=np.add.reduceat(v,where)[done]
    result=np.full((len(t),7),np.nan)
    if len(price)<2:return result
    md=avg(price,12)-avg(price,26)
    hist=md-avg(md,9)
    e13=avg(price,13);e26=avg(price,26)
    direction=np.sign(np.diff(hist,prepend=hist[0]))
    closes=np.searchsorted(available,t,side="right")-1
    force=avg(np.diff(price,prepend=price[0])*size,2)
    before=np.maximum(closes,0)
    stale=last[group[t]]==t
    current=group[t]-1+stale
    permitted=(closes>=0)&(periods[done][before]==current)
    for j,(x,warm) in enumerate([(direction,100),(hist,100),(np.diff(e13,prepend=e13[0]),27),
                     (np.diff(e26,prepend=e26[0]),27),(force,2),(e13-e26,26),
                     (np.diff(price,prepend=price[0]),2)]):
        ok=permitted&(closes>=warm-1)
        if j==4:
            consecutive=np.r_[False,np.diff(periods[done])==1]
            ok&=consecutive[before]
        result[ok,j]=x[before[ok]]
    return result


def main():
    q,x=inputs();cal=Calendar(q.days);files=raw_map();lib=Library(x)
    periods=[context(cal.date,k) for k in ["W-SUN","M"]]
    w=np.full((x.n,2,7),np.nan);start=time.monotonic()
    for s in range(q.S):
        a,b=x.cuts[s:s+2]
        if a==b:continue
        t,c,h,l,v,ok=prices(q,s,files,cal)
        for g in chunks(q,s,t,ok):
            if len(g)<27:continue
            ts=t[g];idx=np.flatnonzero(np.isin(x.t[a:b],ts))+a
            if not len(idx):continue
            pick=np.searchsorted(ts,x.t[idx])
            for j,p in enumerate(periods):w[idx,j]=time_fields(ts,c[g],v[g],p)[pick]
        if (s+1)%1200==0:print("time",s+1,round(time.monotonic()-start,1),flush=True)
    e=state()[x.s,x.t]
    for f,label in enumerate(["周","月"]):
        d=w[:,f]
        for k,name in enumerate(["MACD 柱抬高","MACD 柱在零轴上","EMA13 上升","EMA26 上升",
                               "EFI2 在水下","EMA13 高于 EMA26","收盘上涨"]):
            lib.add(f"slow_{f}_{k}","已完成"+label+"线",label+"线 "+name,
                    d[:,k]<0 if k==4 else d[:,k]>0,np.isfinite(d[:,k]),src="跨周期")
        for side,txt in [(1,"同升"),(-1,"同降")]:
            lib.add(f"both_{f}_{side}","已完成"+label+"线",label+"线双 EMA "+txt,
                 (d[:,2]*side>0)&(d[:,3]*side>0),np.isfinite(d[:,2])&np.isfinite(d[:,3]),src="跨周期")
        pulse=e["code"] if f==0 else -w[:,0,4]
        short_name="日" if f==0 else "周"
        lib.add(f"triple_{f}","三重滤网",f"{label} MACD 柱与提示同向且{short_name} EFI2 处于回调侧",
              (d[:,0]*x.d>0)&(pulse*x.d>0),np.isfinite(d[:,0])&np.isfinite(pulse),src="跨周期")
    lib.export("slow_frames")
    print("fields",len(lib.codes),flush=True)


if __name__=="__main__":main()
