"""Verify against the stored data with separate arithmetic, independent conditional means and fixtures."""
from efi_events import *
from efi_stats import hac
from reviewed_actions import EVENTS as ACTIONS
from efi_daily import PRIMARY


def clocks(q):
    x=read("inputs")
    assert x.bad.sum()==0
    assert set(x[x.signal_diffs>0].symbol).issubset({a[0] for a in ACTIONS})
    a=events();flags=state();cal=Calendar(q.days);files=raw_map()
    rng=np.random.default_rng(198514)
    checks=np.unique(np.r_[rng.choice(q.S,140,replace=False),x[x.signal_diffs>0].s.to_numpy(),[687,856,915]])
    valid=0
    for s in checks:
        t,c,h,l,v,good=prices(q,s,files,cal)
        for g in chunks(q,s,t,good):
            if len(g)<27:continue
            u=t[g];bar=flags[s,u];ok=(bar["flags"]&MASK)!=0
            change=np.diff(c[g],prepend=c[g[0]])
            change[abs(change)<c[g]*1e-12]=0.
            for n,field in [(2,"code"),(13,"slow")]:
                alpha=2/(1+n)
                e=np.zeros(len(u))
                for i,force in enumerate(change*v[g]):
                    if i:e[i]=alpha*force+(1.-alpha)*e[i-1]
                prev=np.roll(e,1);older=np.roll(e,2)
                buy=(e<0)&(e>prev)&(prev>older)&(abs(e)<abs(prev)*.5)
                sell=(e>0)&(e<prev)&(prev<older)&(abs(e)<abs(prev)*.5)
                np.testing.assert_array_equal(buy[ok],(bar[field]==4)[ok])
                np.testing.assert_array_equal(sell[ok],(bar[field]==-4)[ok])
                if n==2:
                    at=ok&(change==0)&(prev!=0)
                    np.testing.assert_allclose(bar["ratio"][at],1/3.,rtol=1.e-6)
            valid+=int(ok.sum())
    sample=np.sort(rng.choice(len(a),size=35000,replace=False))
    rows=a[sample]
    for j,h in enumerate(H):
        chosen=np.isfinite(rows["ret"][:,j])
        r=rows[chosen]
        s=r["s"];t=r["t"]
        expected=q.bars["cl"][s,t+h]/q.bars["op"][s,t+1]-1.
        np.testing.assert_allclose(expected,r["ret"][:,j],atol=0,rtol=0)
        for shift in range(1,h+1):
            assert not np.any(q.bars["flag"][s,t+shift]&BLOCK)
    return dict(stocks_checked=len(checks),states_checked=valid,forward_sample=len(rows))


def verify(q):
    family=read("family64")
    assert len(family)==64
    assert not family.duplicated(["side","horizon","pair","metric"]).any()
    assert (family.holm.between(0,1)&(family.holm>=family.p-1.e-12)).all()
    tab=pd.read_parquet(OUT/"daily_spread.parquet")
    rng=np.random.default_rng(81729)
    a=events()
    lo,hi=q.span("test")
    sample=np.unique(np.r_[np.arange(lo,lo+3),rng.integers(lo,hi-60,size=29),np.arange(hi-4,hi)])
    rs=a[np.isin(a["t"],sample)]
    for row in family.itertuples():
        v=tab[(tab.side==row.side)&(tab.metric==row.metric)&(tab.pair==row.pair)&(tab.horizon==row.horizon)]
        np.testing.assert_allclose(v["diff"].mean(),row.diff,rtol=0,atol=1.e-12)
        np.testing.assert_allclose(row.left-row.right,row.diff,rtol=0,atol=1.e-12)
        assert int(v["diff"].notna().sum())==row.days
        d=rs[clock(rs,row.side,H.index(row.horizon),hi)]
        x=d["code"]*row.side
        m={"full_vs_rest":(x==4,(x>0)&(x!=4)),"one_vs_away":(x>=2,x==1),
           "twice_vs_one":(x>=3,x==2),"half_vs_slow":(x==4,x==3)}
        i,j=m[row.pair]
        assert not (i&j).any()
        ret=d["ret"][:,H.index(row.horizon)]*row.side
        v0=ret if row.metric=="ret" else (ret>1e-12).astype(float)
        y=pd.Series(v0[i],index=d["t"][i]).groupby(level=0).mean()
        z=pd.Series(v0[j],index=d["t"][j]).groupby(level=0).mean()
        expected=(y-z).reindex(sample)
        actual=v.set_index("t")["diff"].reindex(sample)
        np.testing.assert_allclose(actual,expected,atol=1.e-11,rtol=0,equal_nan=True)
    a=read("checks").query("variant=='none' and period=='test'")
    joint=family.merge(a,on=["side","pair","metric","horizon"],suffixes=("_main","_check"))
    assert len(joint)==32
    np.testing.assert_allclose(joint.diff_main,joint.diff_check,atol=2.e-12,rtol=0)
    for h in H:
        for side in SIDES:
            v=read("ratios")
            scope=v[(v.period=="test")&(v.side==side)&(v.horizon==h)].set_index("condition")
            assert scope.loc[["favorable","flat","adverse"],"n"].sum()==scope.at["all","n"]
    # Newey-West score covariance agrees with the explicit Bartlett matrix on a short path.
    v=tab["diff"].to_numpy()[:180]
    se=hac(v,20)["se"]
    ok=np.isfinite(v);r=np.nan_to_num(v-np.nanmean(v))
    times=np.arange(len(v));kernel=np.maximum(0.,1.-abs(times[:,None]-times[None,:])/21.)
    direct=np.sqrt((r@kernel@r)/(ok.sum()*(ok.sum()-1)))
    np.testing.assert_allclose(se,direct,atol=1.e-14)
    return dict(hypotheses=len(family),dates_recomputed=len(sample),comparison_rows=len(joint))


if __name__=="__main__":
    q=Study()
    d={**clocks(q),**verify(q)}
    dump("validation",d);print(d)
