"""Shift whole annual signal clocks against all market dates. The return window is fixed throughout."""
from timing_data import *
from market_gates import definitions


def circular(m,w):
    """Every possible wrapped shift in the year, not a shuffle of individual trades."""
    assert len(m)==len(w)
    return np.asarray([np.dot(w,np.roll(m,int(j))) for j in range(len(m))])


def contrast_clock(q,p,h,frame,market,weight,seed=344981,count=20000):
    lo,hi=q.span(p);right=hi-h
    years=q.years[lo:right]
    val=market[lo:right]
    t=frame.t.to_numpy()-lo
    w=np.zeros(len(years),float)
    w[t]=1. if weight=="date" else frame.n.to_numpy()
    if w.sum()==0:return {}
    w/=w.sum()
    rng=np.random.default_rng(seed)
    samples=np.zeros(count);calendar_mean=0.;active_years=0
    for y in np.unique(years):
        actual=(years==y)&np.isfinite(val)
        if not w[actual].sum():continue
        active_years+=1
        outcomes=circular(val[actual],w[actual])
        samples+=rng.choice(outcomes,size=count)
        calendar_mean+=outcomes.mean()
    observed=(np.nan_to_num(val)*w).sum()
    a,b=np.quantile(samples,[.025,.975])
    return dict(n=len(frame),active_years=active_years,normal=calendar_mean,market=observed,
          strategy=(w[t]*frame.strategy.to_numpy()).sum(),lift=observed-calendar_mean,lo=a,hi=b,
          p_plus=(1+int((samples>=observed-1e-12).sum()))/(1+count),repeats=count)


def run():
    q=Study();d=read("market_daily")
    x=read("fixed_days").query("side==1")
    guards=definitions(d);rows=[]
    for p in DATES:
        lo,hi=q.span(p)
        for scope in ["entries","prompts"]:
            for h in HORIZONS:
                g=x[(x.scope==scope)&(x.horizon==h)&(x.t>=lo)&(x.t+h<hi)].copy()
                m=d["m_1_"+str(h)].to_numpy()
                assert np.allclose(g.market,m[g.t],atol=1.e-11)
                for key in ["always","weak80","dual","dual_up","streak"]:
                    choice=g[guards[key][g.t]]
                    if not len(choice):continue
                    for scheme in ["trade","date"]:
                        t=contrast_clock(q,p,h,choice,m,scheme)
                        rows.append(dict(period=p,horizon=h,scope=scope,key=key,weight=scheme,**t))
        print(p,len(rows),flush=True)
    r=pd.DataFrame(rows)
    base=r.query("key=='always'")
    same=base.merge(read("fixed").query("side==1"),on=["period","horizon","scope","weight"],suffixes=["_sim","_known"])
    assert len(same)==len(base)
    for field in ["market","normal"]:
        np.testing.assert_allclose(same[field+"_sim"],same[field+"_known"],atol=1.e-12)
    np.testing.assert_allclose(same.strategy,same.net,atol=1.e-12)
    save(r,"clock_shifts")
    print(r.query("period=='test' and horizon==20 and scope=='entries' and key in ['always','weak80']")[
           "key weight n normal market lift lo hi p_plus".split()].round(5).to_string(index=False))


if __name__=="__main__":run()
