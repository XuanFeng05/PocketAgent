"""Where does the change relative to holding the SAME ticker come from?"""
from accounts import *
from sensitivity import MAIN


def roll_gain(across,inside,night,day,fee_log):
    """Circular time randomization within each stock-year, preserving exposure masks and fees."""
    result=np.zeros_like(across)
    for x,y in [(across,night),(inside,day)]:
        result+=np.fft.irfft(np.fft.rfft(x,axis=0)*np.fft.rfft(y,axis=0).conj(),n=len(x),axis=0)
    return np.expm1(result+fee_log[None,:])


def attribution(r,v):
    """Exact log-wealth difference versus 100 percent invested, balanced stock-year matrix."""
    e=v.astype(float)-1
    normal=r.mean()
    common=r.mean(axis=1,keepdims=True)-normal
    name=r.mean(axis=0,keepdims=True)-normal
    interaction=r-normal-common-name
    return np.array([np.sum(e*x,axis=0) for x in [normal,common,name,interaction]])


def replay(q,p,h,d,c,yr,rules):
    lo=q.span("test")[0]
    start,first,end,s,notes=cohort(q,p,h,yr)
    n=len(s);m=len(rules);span=end-first+1
    book=Accounts(n,rules)
    night=np.empty((m,span,n),bool);day=np.empty_like(night)
    calendar=c.below.to_numpy();gate=c.gate.to_numpy(bool)
    across=np.empty((span,n));inside=np.empty_like(across)
    for k,t in enumerate(range(first,end+1)):
        j=t-1-lo
        b,r=position_signal(ranking(j,s,h,d),rules,calendar[t-1],gate[t-1])
        op=p["open"][t,s];cl=p["close"][t,s]
        # No exposure before the first order in either account.
        across[k]=np.log(op/p["close"][t-1,s]) if k else 0.
        inside[k]=np.log(cl/op)
        night[:,k]=book.shares>0
        values=book.step(t,op,cl,p["flag"][t,s],b,r)
        day[:,k]=book.day_held
    assert not night[:,0].any()
    # The missing initial overnight component is zero for the hold reference too.
    fee=np.log((1-book.fee)/(1+book.fee))
    returns=values-1
    truth=pd.read_parquet(OUT/"accounts.parquet",columns=["rule","s","ret"],filters=[("year","=",yr)])
    out=[];paths=[];data=[]
    for k,rule in enumerate(rules):
        label=rule.label;actual=returns[k];base=returns[0]
        legacy=truth[truth.rule==label].sort_values("s")
        np.testing.assert_array_equal(s,legacy.s)
        np.testing.assert_allclose(actual,legacy.ret,rtol=0,atol=2.e-12)
        # Rotate only the sessions after the initial open, otherwise a start-of-year
        # artificial zero overnight would be substituted on a random day's actual gap.
        random=roll_gain(across[1:],inside[1:],night[k,1:],day[k,1:],
                         book.buys[k]*fee+inside[0]*day[k,0])
        np.testing.assert_allclose(random[0],actual,rtol=0,atol=2.e-11)
        ref=random[1:].mean(axis=0)
        parts=attribution(across[1:],night[k,1:])+attribution(inside,day[k])
        fee_diff=fee*(book.buys[k]-1)
        diff=np.log1p(actual)-np.log1p(base)
        np.testing.assert_allclose(parts.sum(axis=0)+fee_diff,diff,rtol=0,atol=2.e-11)
        # For ties use an absolute tolerance so empty paths do not count as beats.
        mask=abs(actual-ref)>1.e-10
        item=dict(year=yr,rule=label,n=n,actual=actual.mean(),hold=base.mean(),random=ref.mean(),
             edge=(actual-ref).mean(),success_share=((actual-ref)>1.e-10).mean(),
             success_active=((actual-ref)[mask]>0).mean() if mask.any() else np.nan,
             better_hold=((actual-base)>1.e-10).mean(),true_log=diff.mean(),
             passive=parts[0].mean(),calendar=parts[1].mean(),tilt=parts[2].mean(),specific=parts[3].mean(),
             fees=fee_diff.mean(),random_p=np.mean(random.mean(1)>=actual.mean()-1.e-10),
             blind_low=np.quantile(random[1:].mean(1),.025),blind_high=np.quantile(random[1:].mean(1),.975))
        out.append(item)
        paths.append(pd.DataFrame(dict(year=yr,rule=label,offset=np.arange(len(random)),ret=random.mean(1))))
        data.append(pd.DataFrame(dict(year=yr,rule=label,s=s,actual=actual,ref=ref,hold=base,
             median=np.median(random[1:],axis=0),better=(actual-random[1:]>1.e-10).mean(axis=0),
             passive=parts[0],calendar=parts[1],tilt=parts[2],specific=parts[3],fees=fee_diff)))
    print("exposure control",yr,n,flush=True)
    return pd.DataFrame(out),pd.concat(paths,ignore_index=True),pd.concat(data,ignore_index=True)


def intervals(summary,rot):
    rng=np.random.default_rng(110207)
    groups=[]
    for rule,u in summary.groupby("rule"):
        y=u.sort_values("year");b=rot[rot.rule==rule]
        draws=[];delta=y.edge.to_numpy();years=len(y)
        for yr,prices in b.groupby("year"):
            # One lag shared by all names in a year, so market shocks are kept together.
            draws.append(rng.choice(prices.ret.to_numpy(),size=20000))
        cutoff=y.actual.mean()
        elem=np.mean(draws,axis=0)
        boots=rng.choice(delta,size=(20000,years)).mean(1)
        groups.append(dict(rule=rule,observed=cutoff,reference=y.random.mean(),edge=delta.mean(),
                favorable=int((delta>1.e-10).sum()),clock_tail=(1+(elem>=cutoff-1.e-10).sum())/20001,
                low=np.quantile(boots,.025),high=np.quantile(boots,.975),
                drop_best=(delta.sum()-delta.max())/(years-1),drop_worst=(delta.sum()-delta.min())/(years-1)))
    return pd.DataFrame(groups)


def run_clock(q):
    p=panel();h=load("history");d=load("delta");c=calendar(q)
    v=[replay(q,p,h,d,c,yr,MAIN) for yr in range(2019,2027)]
    a,b,y=(pd.concat(list(vv),ignore_index=True) for vv in zip(*v))
    save(a,"clock_years");save(b,"clock_rotations")
    y.to_parquet(OUT/"clock_pairs.parquet",index=False)
    stats=intervals(a,b);save(stats,"clock_interval")
    cols=["actual","hold","random","edge","success_share","success_active","better_hold","true_log",
          "passive","calendar","tilt","specific","fees"]
    result=a.groupby("rule")[cols].mean().reset_index()
    save(result,"clock")
    print(result[["rule","actual","random","edge","passive","calendar","tilt","specific","fees"]].round(5).to_string(index=False))


if __name__=="__main__":run_clock(Study())
