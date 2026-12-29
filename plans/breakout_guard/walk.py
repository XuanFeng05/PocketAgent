"""Secondary walk-forward check of a possible high-value tail among 60-session breaks."""
from guard_accounts import *
from guard_features import get_features,features,outcomes
from event_model import inputs_x,encode,pred_y


def build_sample(m,b):
    f=features(m,b) if b.period.startswith("(") else get_features(b)
    labels,ok=pred_y(m,b,outcomes(m,b))
    return inputs_x(m,b,f)[ok],labels[:,-1],f.t.to_numpy()[ok],f.new60.to_numpy()[ok]


def estimate(x,y,t,breaks):
    rules=np.nanquantile(x,np.arange(.01,1,.01),axis=0)
    train=encode(x,rules)
    w=1./np.sqrt(np.bincount(t)[t]);w/=w.sum()
    ridge=np.eye(train.shape[1])*.035;ridge[0,0]=0
    beta=np.linalg.solve(train.T@(train*w[:,None])+ridge,train.T@(w*y))
    top=train[breaks]@beta
    threshold=np.quantile(top,[.90,.95])
    return rules,beta,threshold


def model_store(m):
    old=build_sample(m,reference(m,"early"))
    locked=estimate(*old)
    rows=[]
    for y in range(2019,2027):
        prior=m.jan(y)
        if y==2019:
            x,r,t,v=old
        else:
            new=build_sample(m,reference(m,(2019,y-1)))
            x,r,t,v=[np.concatenate(pair,axis=0) for pair in zip(old,new)]
        assert t.max()+60<prior
        keep=t>=m.jan(y-5)
        for tag,model,pick in (("fixed",locked,t<m.c0),("expanding",estimate(x,r,t,v),np.ones(len(t),bool)),
                               ("recent",estimate(x[keep],r[keep],t[keep],v[keep]),keep)):
            q,b,th=model
            rows.append(dict(year=y,regime=tag,n=pick.sum(),breakouts=v[pick].sum(),
                        first=m.days[t[pick].min()],last=m.days[t[pick].max()],q90=th[0],q95=th[1]))
            np.savez(OUT/"walk"/f"{tag}{y}.npz",grid=q,coef=b,threshold=th)
        print("train",y,len(t),v.sum(),flush=True)
    save(pd.DataFrame(rows),"walk/model_windows")


def scores(m,b,f,tag):
    x=inputs_x(m,b,f)
    result=np.zeros(len(f));threshold=np.zeros((len(f),2))
    for y in np.unique(b.tape.year):
        i=b.tape.year.to_numpy()==y
        with np.load(OUT/"walk"/f"{tag}{y}.npz",allow_pickle=False) as model:
            result[i]=encode(x[i],model["grid"])@model["coef"]
            threshold[i]=model["threshold"]
    return result,threshold


def failed_break(m,b,f):
    d=b.tape
    names=d.s.to_numpy();started=d.sold.to_numpy()
    ends=d.back.to_numpy();out=ends.copy()
    gate=f.top60.to_numpy();active=(f.new60&~d.initial).to_numpy()
    pending=np.zeros(len(active),bool)
    for k in range(1,int((ends-started)[active].max())):
        day=started+k
        use=np.flatnonzero(active&(day<b.hi)&(day<=ends))
        if not len(use):break
        t=day[use]-1;s=names[use]
        restore=m.rank(t,s)>RESET
        active[use[restore]]=False
        lost=m.valid(t,s)&(m.c[t,s]<gate[use]*(1.-1.e-6))
        pending[use[lost]]=True
        exit_now=~restore&pending[use]&((m.flag[day[use],s]&SELL)>0)
        go=use[exit_now]
        out[go]=day[go];active[go]=False
    return out


def check(m,period):
    b=reference(m,period);d=b.tape;f=get_features(b)
    stock=f.new60.to_numpy()&~d.initial.to_numpy()
    base=make(m,b,"base");anchor,_=replay(m,b,base)
    end=d.back.to_numpy();fail=failed_break(m,b,f)
    summary=[];parts=[];preds=[]
    for tag in ["fixed","expanding","recent"]:
        value,bins=scores(m,b,f,tag)
        if period=="full":
            preds.append(pd.DataFrame(dict(s=d.s,t=d.signal,regime=tag,prediction=value,q90=bins[:,0],
                q95=bins[:,1],breakout=f.new60,first=d.initial)))
        for name,cut in [("q95",bins[:,1]),("q90",bins[:,0]),("zero",0.)]:
            hit=stock&(value>cut)
            for policy,sale in [("skip",end),("fail",fail)]:
                alt=make(m,b,"alt",order=sale,mask=hit,action=policy)
                model,_=replay(m,b,alt)
                acc=stats(anchor[b.cohort],model[b.cohort],"initial")
                z=paired_stats(d,base,alt,mask=stock)
                risk=paired_stats(d,base,alt)
                attr=alt.delta[hit]
                days=d.signal.to_numpy()[hit]
                grouped=pd.Series(attr).groupby(days).sum()
                year=pd.Series(attr).groupby(m.years[days]).mean()
                rec=dict(period=period,regime=tag,choice=name,action=policy)
                if len(attr):
                    mean=attr.mean();perday=pd.Series(attr).groupby(days).mean().mean()
                    se=inference(np.bincount(days-b.lo,weights=attr,minlength=b.hi-b.lo),
                        np.bincount(days-b.lo,minlength=b.hi-b.lo).astype(float),boots=2000)
                else:mean=perday=np.nan;se={}
                summary.append(dict(**rec,n=len(attr),dates=len(grouped),initial=len(model[model.cohort]),
                    annual=acc["annual"],base_annual=acc["base_ann"],paired=acc["annual_gap"],dd=acc["dd"],
                    improved=acc["beat"],worse=acc["lose"],mean=mean,perday=perday,lo=se.get("lo"),hi=se.get("hi"),
                    boot_lo=se.get("boot_lo"),boot_hi=se.get("boot_hi"),drop_best=se.get("drop_best"),
                    up=int((year>0).sum()),years=len(year),reduction=z["pain_reduction"],shelter=z["protection"],
                    saved20=z["up20_before"]-z["up20"],saved50=z["up50_before"]-z["up50"],lost10=z["down10_lost"],
                    kept10=z["keep10"],whole_loss=risk["pain_reduction"],whole_shelter=risk["protection"]))
                for y,v in year.items():
                    parts.append(dict(**rec,year=y,n=(m.years[days]==y).sum(),diff=v))
    if preds:pd.concat(preds).to_parquet(OUT/"walk/scores.parquet",index=False)
    return pd.DataFrame(summary),pd.DataFrame(parts)


if __name__=="__main__":
    with study_command(OUT/"walk"):
        (OUT/"walk").mkdir(exist_ok=True)
        m=Market()
        if "--reuse" not in sys.argv:model_store(m)
        half=[check(m,k) for k in ["dev","late","full"]]
        a,y=(pd.concat(x,ignore_index=True) for x in zip(*half))
        save(a,"walk/summary");save(y,"walk/years")
        print(a[a.choice=="q95"][["period","regime","action","n","mean","paired","shelter","saved20","lost10","up","years"]].round(4).to_string(index=False))
