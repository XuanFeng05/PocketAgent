"""A second implementation of the risk/neutral rule. All experiments here are exploratory."""
from continuous import *
from old_window import Historical

@dataclass(frozen=True)
class Trial:
    name:str
    model:str="C"
    risk:float=.1
    resume:float=.50
    spacing:int=20
    fee:float=.001
    delay:int=0
    max_wait:int=0
    atr:float=0.
    first:str="held"
    strict:bool=False


CASES=[Trial("hold",risk=-1),Trial("middle"),Trial("return40",resume=.4),Trial("return60",resume=.6),
       Trial("alert05",risk=.05),Trial("alert15",risk=.15),Trial("daily",spacing=1),
       Trial("restore60",max_wait=60),Trial("fee3",fee=.003),Trial("lag_one",delay=1),
       Trial("strict5",strict=True),Trial("cash",first="cash"),Trial("after_risk",first="cycle"),
       *[Trial(m,model=m) for m in ("A","B","D","EMA","Self","Delta")]]


def test_paths(q,p,h,d,s,first,end,trials=CASES,trace=False):
    lo,_=q.span("test")
    k=len(trials);n=len(s)
    def prop(x):return np.array([getattr(z,x) for z in trials])[:,None]
    fee=prop("fee");strict=prop("strict");delay=prop("delay")
    # Ranks are stored in float32. Match the inclusive threshold at exactly 10%.
    risk=prop("risk").astype("f4");level=prop("resume").astype("f4")
    spacing=prop("spacing");limit=prop("max_wait");start=prop("first")
    value=np.ones((k,n));peak=value.copy();draw=np.zeros((k,n))
    units=draw.copy();time_in=np.zeros((k,n),"i4");count=time_in.copy();sells=time_in.copy()
    cooldown=time_in.copy();order_to=np.full((k,n),-1,int);out_since=order_to.copy()
    off=np.zeros((k,n),bool);armed=off.copy();curve=[];last=None
    multiple=prop("atr");with_price=bool(multiple.any())
    if with_price:
        trigger=np.full((k,n),np.inf);vol=np.full((k,n),np.nan)
    for t in range(int(first.min()),end+1):
        live=t>=first;initial=t==first
        flag=p["flag"][t,s];op=p["open"][t,s];cl=p["close"][t,s]
        at=ranking(t-lo-1,s,h,d)
        score=np.stack([at[z.model] if z.model in at else at["C"] for z in trials])
        previous=last if last is not None else np.full_like(at["C"],np.nan)
        if delay.any():score=np.where(delay==0,score,previous)
        last=at["C"]
        held=units>0
        # A first-day passive purchase is shared. The delayed policy cannot issue
        # an order sourced before its own comparison starts.
        known=(t>=first+delay)
        alarm=(score<=risk)&(t>=cooldown)&known
        cooldown=np.where(alarm,t+spacing,cooldown)
        new_alarm=alarm&(held|initial)
        order_to=np.where(new_alarm,t+18,order_to)
        if with_price:
            known_atr=p["atr"][t,s]*p["close"][t-1,s]
            vol=np.where(new_alarm,known_atr,vol)
        want_exit=held&(order_to>=t)
        must_sell=want_exit&((flag&np.where(strict,STRICT_SELL,SELL))!=0)
        if with_price:
            trigger=np.where(must_sell&(multiple>0),op+vol*multiple,trigger)
        # The end-of-day mark of a live position includes the cost of selling it.
        i,a=np.where(must_sell)
        value[i,a]=units[i,a]*op[a]*(1-fee[i,0])
        units[i,a]=0
        sells+=must_sell
        off|=initial|must_sell
        out_since=np.where(initial|must_sell,t,out_since)
        armed|=alarm
        first_order=initial&~alarm&(start=="held")
        react=off&~held&((score>level)|((limit>0)&(t-out_since>=limit)))
        if with_price:
            react|=off&~held&((p["flag"][t-1,s]&VALID)!=0)&(p["close"][t-1,s]>trigger)
        react&=(start!="cycle")|armed
        should_enter=(first_order|react)&live
        # Strict 5% stress applies to new signals. The common first open is
        # executable under the reference price-limit convention.
        fill=should_enter&(initial|((flag&np.where(strict,STRICT_BUY,BUY))!=0))
        i,a=np.where(fill)
        units[i,a]=value[i,a]/(op[a]*(1+fee[i,0]))
        count+=fill
        off[fill]=False;order_to[fill]=-1
        if with_price:trigger[fill]=np.inf
        invested=units>0
        value=np.where(invested,units*cl*(1-fee),value)
        time_in+=invested
        peak=np.maximum(value,peak);draw=np.minimum(draw,value/peak-1)
        if trace:curve.append(value[1].copy())
    if trace:np.save(OUT/"risk_nav.npy",np.array(curve,dtype="<f4"))
    result=[]
    for j,key in enumerate(trials):
        result.append(pd.DataFrame(dict(rule=key.name,s=s,value=value[j],base=value[0],dd=draw[j],base_dd=draw[0],
           active=time_in[j]/(end+1-first),buys=count[j],sells=sells[j],held=units[j]>0)))
    return pd.concat(result,ignore_index=True)


def validation(q):
    lo,hi=q.span("test");p=panel();h=load("history");d=load("delta")
    s,first,ok=participation(q,p,h)
    s=s[ok];first=first[ok];first_group=first==lo+1
    samples=[];eras=[]
    old=Historical(q,2014,2019)
    for tag,sub,history,other in [("original",q,h,d),("past",old,load("past_scores"),load("past_ema"))]:
        a,b=sub.span("test")
        trials=CASES if tag=="original" else [x for x in CASES if x.model not in ["D","Self","Delta"]]
        for yr in np.arange(sub.years[a],sub.years[b-1]+1):
            start,day,end,ids,_=cohort(sub,p,history,yr)
            stats=test_paths(sub,p,history,other,ids,np.full(len(ids),day),end,trials)
            for rule,v in stats.groupby("rule"):
                hold=v.base if rule!="fee3" else v.base*(.997/1.003)/(.999/1.001)
                diff=v.value-hold
                eras.append(dict(tag=tag,year=yr,rule=rule,n=len(v),ret=v.value.mean()-1,base=hold.mean()-1,
                   edge=diff.mean(),beat=(diff>1.e-10).mean(),draw=v.dd.mean(),exposure=v.active.mean(),
                   sold=v.sells.mean(),positive=(v.value>1+1.e-10).mean()))
            print("replay",yr,flush=True)
    y=pd.DataFrame(eras)
    for tag,name in [("original","reentry_years"),("past","reentry_past_years")]:
        v=read(name);u=y[(y.tag==tag)&(y.rule=="middle")].merge(v[v.rule=="middle"],on="year")
        np.testing.assert_allclose(u.ret,u["mean"],atol=1.e-12)
        np.testing.assert_allclose(u.draw_x,u.draw_y,atol=1.e-12)
    save(y,"risk_years")
    yrstats=y.groupby(["tag","rule"]).agg(average=("ret","mean"),hold=("base","mean"),edge=("edge","mean"),
              up=("edge",lambda x:int((x>1.e-10).sum())),draw=("draw","mean"),invest=("exposure","mean")).reset_index()
    save(yrstats,"risk_annual")
    data=test_paths(q,p,h,d,s,first,hi-1,trace=True)
    y0=(np.datetime64(q.days[hi-1])-np.asarray(q.days[first],dtype="datetime64[D]")).astype(float)/365.2425
    labels=pd.DataFrame(dict(s=s,years=y0,first=first,cohort=first_group,
        end_ok=(p["flag"][hi-1,s]&VALID)>0,end_free=(p["flag"][hi-1,s]&SELL_C)>0))
    data=data.merge(labels,on="s")
    data.loc[data.rule=="fee3","base"]*=(.997/1.003)/(.999/1.001)
    old=pd.read_parquet(OUT/"reentry_long.parquet",filters=[("rule","=","middle")])
    current=data[data.rule=="middle"].merge(old,on="s",suffixes=("","_original"))
    assert len(current)==len(old)
    for v,ref in [("value",current.ret+1),("dd",current.dd_original),("active",current.exposure),("buys",current.buys_original)]:
        np.testing.assert_allclose(current[v],ref,atol=1.e-10)
    data.to_parquet(OUT/"risk_comparison.parquet",index=False)
    np.save(OUT/"risk_names.npy",s.astype("<i2"))
    for group,v in [("initial",data[data.cohort]),("later",data[~data.cohort&(data.years>=3)]),
                  ("quoted",data[data.cohort&data.end_ok]),("terminal_zero",data[data.cohort])]:
        for name,z in v.groupby("rule"):
            v0=z.base.to_numpy();v1=z.value.to_numpy()
            if group=="terminal_zero":
                v0=np.where(~z.end_ok,0.,v0);v1=np.where(~z.end_ok&z.held,0.,v1)
            g=v1**(1/z.years.to_numpy())-1;b=v0**(1/z.years.to_numpy())-1
            md=np.where((group=="terminal_zero")&~z.end_ok&z.held,-1,z.dd)
            samples.append(dict(group=group,rule=name,n=len(z),median=np.median(g),base=np.median(b),
                  mean=g.mean(),beat=(g>b+1.e-10).mean(),med_diff=np.median(g-b),
                  draw=np.median(md),invest=z.active.mean(),buys=(z.buys/z.years).mean(),
                  up20=(g>=.20).mean(),joint=((g>=.2)&(md>=-.15)).sum(),
                  together=((g>b+1.e-10)&(md>z.base_dd.to_numpy()+1.e-10)).mean()))
    result=pd.DataFrame(samples);save(result,"risk_summary")
    print(result.loc[result.group=="initial",["rule","median","beat","draw","invest","together"]].round(4).to_string(index=False))


if __name__=="__main__":validation(Study())
