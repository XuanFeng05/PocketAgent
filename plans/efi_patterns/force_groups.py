"""Descriptive dose response and turnover decomposition on the common sign / date universe."""
from force_bench import *
from efi_stats import hac,safe,contrast

NAMES=["base","pressure","vol","vol15","vol3","price","neither","vol_only","efi_only",
       "both","price_normal","P0V1","P1V1","new_ext","new_vol","clean_ext","clean_vol","clean",
       "vol_0","vol_1","vol_2","vol_3","vol_4","vol_5","vol_6",
       "strength_0","strength_1","strength_2","strength_3","strength_4","strength_5","strength_6"]
METRICS=["ret","up","down","bigloss","biggain","trim"]
PAIRS={"extreme":("pressure","base-pressure"),"volume":("vol","base-vol"),
    "price":("price","base-price"),"volume15":("vol15","base-vol15"),
    "volume3":("vol3","base-vol3"),"conditional_low":("vol_only","neither"),
    "conditional_high":("both","efi_only"),"conditional_vol":("both","vol_only"),
    "conditional_dry":("efi_only","neither"),"at_price":("P1V1","price-P1V1"),
    "normal_price":("P0V1","price_normal-P0V1"),"first_ext":("new_ext","base-pressure"),
    "first_vol":("new_vol","base-vol"),"clean_ext":("clean_ext","clean-clean_ext"),
    "clean_vol":("clean_vol","clean-clean_vol")}


def collect(q):
    ev=events();feature=lab();b=bench()
    output=np.zeros((2,len(H),len(NAMES),q.T,1+len(METRICS)),"f8")
    for start in range(0,len(ev),300000):
        sl=slice(start,start+300000);a=feature[sl]
        for j,s in enumerate(SIDES):
            keep=(a["ready"]>0)&(ev["code"][sl]*s>0)
            x=a[keep];r=ev[sl][keep];v=b[sl][keep]
            high=x["ext"]==s
            vol=v["shock"]>0
            price=v["price"]*s>=2.
            volbin=np.searchsorted([.5,.8,1.,1.5,2.,3.],v["vol"],side="right")
            strbin=np.searchsorted([.25,.5,1.,1.5,2.,3.],x["strength"]*s,side="right")
            masks=[np.ones(len(x),bool),high,vol,v["vol"]>=1.5,v["vol"]>=3.,price,~vol&~high,vol&~high,
                high&~vol,high&vol,~price,~price&vol,price&vol,high&(v["time20"]==0),vol&(v["v_time20"]==0)]
            for k,h in enumerate(H):
                valid=clock(r,s,k,q.T)
                clean=(((r["entry"]&(BUY|SELL))==(BUY|SELL))&
                       ((r["marks"]&(1<<(k+8)))==0)&(np.abs(r["move"])<.095))
                data=masks+[high&clean,vol&clean,clean]+[volbin==g for g in range(7)]+[strbin==g for g in range(7)]
                assert len(data)==len(NAMES)
                for pos,mask in enumerate(data):
                    ids=np.flatnonzero(mask&valid)
                    t=r["t"][ids];y=r["ret"][ids,k]
                    for m,val in enumerate([None,y,y>1.e-12,y< -1.e-12,y<=-.10,y>=.10,np.clip(y,-.3,.3)]):
                        output[j,k,pos,:,m]+=np.bincount(t,weights=val,minlength=q.T)
        if start%2400000==0:print("groups",start,flush=True)
    np.save(OUT/"cohorts.npy",output)
    return output


def summarize(q,x):
    rows=[];contrast_rows=[];annual=[]
    for period in ERAS:
        lo,hi=q.span(period)
        for j,s in enumerate(SIDES):
            for k,h in enumerate(H):
                meta=dict(period=period,side=s,horizon=h)
                scope=x[j,k,:,lo:hi-h]
                m={name:scope[pos] for pos,name in enumerate(NAMES)}
                def find(key):
                    if "-" not in key:return m[key]
                    a,b=key.split("-")
                    return m[a]-m[b]
                for name,g in m.items():
                    valid=g[:,0]>0
                    if not valid.any():continue
                    avg=(g[valid,1:]/g[valid,0,None]).mean(axis=0)
                    rows.append(dict(**meta,name=name,n=int(g[:,0].sum()),dates=int(valid.sum()),
                                **dict(zip(METRICS,avg))))
                for name,(left,right) in PAIRS.items():
                    g=find(left);d=find(right)
                    for i,metric in enumerate(METRICS,1):
                        res,spread=contrast(g,d,i,h)
                        contrast_rows.append(dict(**meta,name=name,metric=metric,**res))
                        if period in ("early","test") and h==20 and metric=="ret" and name in (
                                "extreme","volume","conditional_vol","conditional_low","price"):
                            now=q.years[lo:hi-h]
                            for year in np.unique(now):
                                value=spread[now==year]
                                annual.append(dict(**meta,year=year,name=name,days=int(np.isfinite(value).sum()),
                                                  diff=np.nanmean(value)))
    d=pd.DataFrame(contrast_rows)
    save(pd.DataFrame(rows),"cohorts");save(d,"dose");save(pd.DataFrame(annual),"dose_annual")
    print(d.query("period=='test' and horizon==20 and metric=='ret'")[
        "side name left_n left right diff lo hi".split()].round(4).to_string(index=False))


if __name__=="__main__":
    q=Study()
    summarize(q,collect(q))
