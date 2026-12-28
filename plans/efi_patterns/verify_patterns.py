"""Audit reversal clocks, input histories and random benchmarks independently of the report."""
from force_lab import *
from force_bench import bench
from sell_clock import load_sets,grade_clock
from efi_data import TURNS


def external_check(q):
    """Reconstruct a stratified sample with raw, direct rolling calculations."""
    calendar=Calendar(q.days);source=raw_map();rng=np.random.default_rng(523151)
    p=pd.read_parquet(OUT/"probes.parquet",filters=[("window","==",20)])
    feature=lab();v=bench();rec=events()
    both=p[p.duplicated(["s","t"],keep=False)&p.reclaim&(p.ef2>=0)]
    dual=both[both.duplicated(["s","t"],keep=False)]
    symbols=np.unique(np.r_[rng.choice(q.S,180,replace=False),dual.s.to_numpy(),856,915,2186,2394])
    subset=p[p.s.isin(symbols)]
    cases=0;counts=0
    edges=np.searchsorted(rec["s"],np.arange(q.S+1))
    for s,stock in subset.groupby("s"):
        t,c,h,l,vol,ok=prices(q,s,source,calendar)
        u=stock.t.to_numpy()
        for g in chunks(q,s,t,ok):
            if len(g)<27:continue
            ts=t[g];cc=c[g];vv=vol[g]
            loc=np.arange(edges[s],edges[s+1]);keep=loc[np.isin(rec["t"][loc],ts)]
            k=np.searchsorted(ts,rec["t"][keep])
            ratio=vv/pd.Series(vv).shift(1).rolling(20).mean().to_numpy()
            hits=ratio>=2.
            np.testing.assert_array_equal(hits[k],v["shock"][keep]>0)
            prev=pd.Series(hits.astype(float)).shift(1).rolling(20,min_periods=1).sum().to_numpy()
            np.testing.assert_array_equal(prev[k].astype(int),v["v_time20"][keep])
            counts+=len(k)
            d=np.r_[0,np.diff(cc)]
            d[abs(d)<cc*1e-12]=0.
            f=np.zeros((len(g),4))
            for j in range(1,len(g)):
                for idx,alpha in enumerate((2/3,2/3,1/7,1/7)):
                    impulse=d[j]*(vv[j] if idx%2==0 else 1.)
                    f[j,idx]=(1-alpha)*f[j-1,idx]+alpha*impulse
            for r in stock[np.isin(u,ts)].itertuples():
                i=np.searchsorted(ts,r.t);m=np.searchsorted(ts,r.p)
                prices0=l[g] if r.side>0 else h[g]
                value=prices0*r.side
                low=min(value[i-20:i])
                # Resolve ties by searching from the most recent prior day.
                ref=next(j for j in range(i-1,i-21,-1) if value[j]<=low+abs(low)*1.e-11)
                assert m==ref and i-ref>=5 and i-ref<=20
                assert max(r.side*(cc[m+1:i]/prices0[m]-1))>=.05-1.e-10
                assert value[i]<value[m]
                assert bool(r.reclaim)==bool(r.side*(cc[i]-prices0[m])>1.e-11*prices0[m])
                for j,name in enumerate(("ef2","dp2","ef13","dp13")):
                    early=min(f[m-2:m+1,j]*r.side);new=min(f[i-2:i+1,j]*r.side)
                    flag=-1 if max(early,new)>=0 else int(new>early)
                    assert flag==getattr(r,name),(r.s,r.t,name,flag,getattr(r,name))
                cases+=1
    all_dual=np.unique(dual.index0.to_numpy())
    if len(all_dual):
        assert np.all((feature["reclaim_low"][all_dual]>0)&(feature["reclaim_high"][all_dual]>0))
    return dict(stocks_with_probes=int(subset.s.nunique()),probes=cases,volume_days=counts,dual=len(all_dual))


def waiting(q):
    sets=load_sets(True,True,True)
    z,grade,_,_=grade_clock(q,events(),bench(),sets)
    starts=set(sets["balanced"][0].tolist())
    df=pd.read_parquet(OUT/"sell_wait_ledger.parquet")
    for threshold in (1,2):
        high=set(z[grade>=threshold].tolist())
        for r in df[df.gate==threshold].itertuples():
            k=int(r.s*q.T+r.t);reason="time"
            for p in range(k+1,k+r.days+1):
                if p in high:reason="high";break
                if p in starts:reason="opposite";break
            assert reason==r.why
            j=p+1;last=q.T*(r.s+1)
            while j<last and not q.flat["flag"][j]&SELL:j+=1
            if r.valid:
                assert j%q.T==r.exit and k%q.T+1==r.base
                assert q.flat["flag"][k+1]&SELL
                assert not (q.flat["flag"][k+2:j+1]&BLOCK).any()
                assert abs(r.change-(q.flat["op"][j]/q.flat["op"][k+1]-1))<1.e-12
    base=read("trade_filter").query("rule=='baseline' and scope=='priced'").set_index(["period","side"])
    old=pd.read_csv(TURNS/"online.csv").query("rule=='balanced' and method=='limits' and scope=='priced'").set_index(["period","side"])
    for k in ("n","net","win","p05"):np.testing.assert_allclose(base[k],old.loc[base.index,k],atol=1.e-11)
    return len(df)


def reconcile(q):
    totals={}
    for name,n in [("main20",20),("probe24",24),("volume12",12)]:
        d=read(name)
        assert len(d)==n and (d.holm>=d.p-1.e-14).all()
        np.testing.assert_allclose(d.left-d.right,d["diff"],atol=5e-12)
        totals[name]=len(d)
    dd=read("benchmarks")
    d=dd[dd.ref.isin(["no_div","market_common","nondiv_common"])].pivot(
        index=["period","key","horizon","scope","metric"],columns="ref",values="diff")
    np.testing.assert_allclose(d.market_common-d.nondiv_common,d.no_div,rtol=0,atol=1e-11)
    raw=read("viability")
    assert (raw.attempts==raw.observed+raw.misses+raw.late+raw.unmarked).all()
    v=read("volume12").query("key=='repeat_vs_first'").set_index(["side","metric"])
    stage=read("stages").query("period=='test' and method=='day'").set_index(["side","metric"])
    np.testing.assert_allclose(v["diff"],stage.loc[v.index,"diff"],atol=1e-12)
    tab=read("grade_contrasts")
    cond=read("conditional").query("universe=='balanced' and key=='volume' and metric=='ret'")
    direct=tab.query("scope=='all' and key=='volume' and method=='day' and metric=='ret'")
    chk=cond[cond.side==-1].merge(direct,on=["period","horizon"])
    assert len(chk)==24
    np.testing.assert_allclose(chk.diff_x,chk.diff_y,atol=1.e-12)
    return totals


def main():
    q=Study()
    reference=external_check(q)
    print(reference,flush=True)
    n=waiting(q);totals=reconcile(q)
    result=dict(**reference,replayed_waits=n,tests=totals)
    (OUT/"verified.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    print(result,flush=True)


if __name__=="__main__":main()
