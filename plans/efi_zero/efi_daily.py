"""Date-matched non-overlapping comparison groups. Mean magnitude first, frequency separately."""
from efi_events import *
from efi_stats import contrast,holm,descriptive,safe
PRIMARY={"full_vs_rest":("rule","rest"),"one_vs_away":("one","away"),
         "twice_vs_one":("twice","one_only"),"half_vs_slow":("rule","slow")}
OTHER={"full_vs_sign":("rule","sign"),"full_vs_random":("rule","random"),
        "sign_vs_random":("sign","random"),"twice_vs_rest":("twice","not_twice"),
        "full_vs_away":("rule","away"),"slow_vs_one":("slow","one_only")}
CONTEXT={"all":[0,1,2,3],"weekly":[1,2,3],"expanded":[2,3],"band":[2],"outer":[3]}
METRICS=["ret","win"]


def generate(q,alt="code"):
    a=events()
    # H x side x session x {no weekly filter, weekly only, weekly band, weekly extension}
    # x {outside the sign, away, once only, twice but slower, twice and under half} x sums.
    result=np.zeros((4,2,q.T,4,5,6),"f8")
    info=np.zeros((4,2,q.T,5,5),"i8")
    begin=time.monotonic()
    for start in range(0,len(a),400000):
        z=a[start:start+400000].copy()
        t=z["t"].astype("i4")
        for j,side in enumerate(SIDES):
            code=np.maximum(side*z[alt],0).astype("i4")
            v=level(z,side)
            key=t*20+v*5+code
            permitted=(z["entry"]&(BUY if side==1 else SELL))>0
            for i,h in enumerate(H):
                live=permitted&np.isfinite(z["ret"][:,i])
                used=key[live]
                y,net=direction(z["ret"][:,i][live],side)
                blocked=(z["marks"][live]&(1<<(i+4*j)))==0
                for p,values in enumerate((None,y,y>1.e-12,net,net>1.e-12,blocked)):
                    result[i,j,:,:,:,p]+=np.bincount(used,weights=values,minlength=q.T*20).reshape(q.T,4,5)
                if alt=="code":
                    why=np.select([~permitted,~live,~((z["marks"]&(1<<(i+4*j)))>0)],[1,2,3],default=0)
                    info[i,j]+=np.bincount(t*25+code*5+why,minlength=q.T*25).reshape(q.T,5,5)
        if start%2400000==0:print(alt,start,round(time.monotonic()-begin,1),flush=True)
    np.save(OUT/("daily_"+alt+".npy"),result)
    if alt=="code":np.save(OUT/"execution.npy",info)
    return result


def groups(table):
    v=table[:,1:,:].sum(axis=1)
    g={"random":table.sum(axis=1),"sign":v,
       "away":table[:,1,:],"one_only":table[:,2,:],"slow":table[:,3,:],"rule":table[:,4,:]}
    g.update(one=v-g["away"],twice=g["slow"]+g["rule"],rest=v-g["rule"],not_twice=g["away"]+g["one_only"])
    return g


def evaluate(q,table,alt="code"):
    summaries=[];rows=[];annual=[];daily=[];or_cases=[]
    for period in ERAS:
        lo,hi=q.span(period)
        for i,h in enumerate(H):
            for j,side in enumerate(SIDES):
                data=table[i,j,lo:hi-h]
                context=CONTEXT if alt=="code" else {"all":CONTEXT["all"]}
                for scene,bins in context.items():
                    counts=groups(data[:,bins].sum(axis=1))
                    meta=dict(period=period,side=side,horizon=h,scene=scene)
                    primary=period=="test" and scene=="all" and alt=="code"
                    for name,item in counts.items():
                        summaries.append(dict(**meta,state=name,**descriptive(item)))
                    for label,(left,right) in {**PRIMARY,**OTHER}.items():
                        for c,metric in enumerate(METRICS,1):
                            key=dict(**meta,pair=label,metric=metric)
                            test,spread=contrast(counts[left],counts[right],c,h,
                                      primary and label in PRIMARY)
                            rows.append(dict(**key,**test))
                            if primary and label in PRIMARY:
                                for year in np.unique(q.years[lo:hi-h]):
                                    vals=spread[q.years[lo:hi-h]==year]
                                    valid=vals[np.isfinite(vals)]
                                    if len(valid):annual.append(dict(**key,year=year,days=len(valid),diff=valid.mean()))
                                daily.append(pd.DataFrame(dict(**key,t=np.arange(lo,hi-h),diff=spread,
                                      left=counts[left][:,0],right=counts[right][:,0])))
                if alt=="code":
                    band=groups(data[:,2])
                    outer=groups(data[:,3])
                    for name in ("sign","one","twice","rule"):
                        both=band["random"]+outer[name]
                        or_cases.append(dict(period=period,side=side,horizon=h,efi=name,
                            added=int(outer[name][:,0].sum()),core=int(band["random"][:,0].sum()),
                            **descriptive(both)))
    d=pd.DataFrame(rows);s=pd.DataFrame(summaries)
    if alt=="code":
        selected=(d.period=="test")&(d.scene=="all")&d.pair.isin(PRIMARY)
        assert int(selected.sum())==64
        d.loc[selected,"holm"]=holm(d.loc[selected,"p"])
        save(d[selected],"family64")
        save(pd.DataFrame(or_cases),"or_policy")
        save(pd.DataFrame(annual),"yearly")
        pd.concat(daily,ignore_index=True).to_parquet(OUT/"daily_spread.parquet",index=False)
        print(d[selected&(d.horizon==20)]["side pair metric days left right diff lo hi p holm".split()].round(6).to_string(index=False))
    save(s,"performance_"+alt);save(d,"contrasts_"+alt)
    return s,d


if __name__=="__main__":
    q=Study()
    for name in ("code","slow"):
        table=generate(q,name)
        evaluate(q,table,name)
