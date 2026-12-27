"""Independent sample reconstruction and reconciliation of all delivered tables and charts."""
import gzip,json,base64
from core import np,pd,OUT,HERE,csv,summary,HORIZONS,SPANS,bit,inverse_cache
from reviewed_actions import Adjustments
from checks import Samples
from study import windows,locked
from focal import FOCUS
from select_early import choose


def assert_close(x,y,tol=1.e-10):
    np.testing.assert_allclose(x,y,atol=tol,rtol=0,equal_nan=True)


def check_keys(q):
    inv=inverse_cache(q.m)
    n=0;nearly=0;miss=0
    for t in range(q.m.end):
        day=q.book.day(t)
        ids=day["stock"]
        a=q.m.bar[t,ids]
        v=inv[t,ids]
        assert np.array_equal(np.flatnonzero(q.m.bar["valid"][t]),ids)
        n+=len(ids)
        ordinary=(a["px"]>=2.)&(a["amt"]>=3.e7)
        high=bit(a,86)|(a["vol"]>=3)
        for k,base,extremes,score in [
          ("climax_q",bit(a,21),high,-a["d"]),
          ("mirror",bit(a,21),~high,-a["d"]),
          ("inverse",bit(v,22),~high,v["d"])]:
            ok=np.flatnonzero(ordinary&base&extremes)
            order=np.lexsort((ids[ok],score[ok]))
            use=np.sort(ok[order[:(len(ok)+4)//5]])
            assert np.array_equal(use,np.flatnonzero(q.pick(t,k))),(t,k)
        for field,b in [(a,21),(v,22)]:
            borderline=np.abs(np.abs(field["d"].astype(float))-.10)<2.e-8
            nearly+=int(borderline.sum())
            formula=field["d"]>=.10 if b==21 else field["d"]<-.10
            miss+=int(((formula!=bit(field,b))&~borderline).sum())
        assert_close(q.cal.b.iat[t],bit(a,21).mean())
        assert_close(q.cal.a.iat[t],bit(a,29).mean())
        assert_close(q.cal.ib.iat[t],bit(v,22).mean())
        assert_close(q.cal.ia.iat[t],bit(v,30).mean())
    assert miss==0
    return dict(valid_rows=n,checked_dates=q.m.end,independent_membership_dates=q.m.end*3,boundaries=nearly)


def reconcile(q):
    m=q.m
    review=Adjustments(m)
    x=pd.read_parquet(OUT/"cases.parquet")
    t=x.t.to_numpy();s=x.s.to_numpy()
    assert not x.duplicated(["method","date","symbol"]).any()
    assert np.array_equal(m.days[t],x.date)
    assert np.array_equal(m.names[s],x.symbol)
    assert np.array_equal(m.bar["px"][t,s],x.price)
    for a in review.table.itertuples():
        assert abs(a.corrected_gap)<.102
        np.testing.assert_allclose(review(a.ex-1,a.code)/review(a.ex,a.code),a.factor,atol=1e-14)
        np.testing.assert_allclose(review.ratio(a.ex-1,a.code,20),1.,atol=1e-14)
        assert a.source.startswith("https://")
    counted=0
    for h in HORIZONS:
        k=np.flatnonzero((t+h<m.end)&((t>=m.cut)|(t+h<m.cut)))
        gain=np.full(len(t),np.nan)
        for lo in range(0,len(k),2500):
            j=k[lo:lo+2500]
            d=t[j];col=s[j]
            op=m.bar["o"][d+1,col]
            finish=m.bar["c"][d+h,col]
            quarantine=(m.bar["blocked"][d[:,None]+np.arange(1,h+1),col[:,None]]>0).any(1)
            ok=(op>0)&(finish>0)&~quarantine
            for_details=np.ones(len(d))
            # Derive ratios by explicit legs across each dated distribution.
            for event in review.table.itertuples():
                cross=(d+1<event.ex)&(d+h>=event.ex)&(col==event.code)
                for_details[cross]*=(10+event.extra_per10)*event.prev_price/(10*event.prev_price-event.cash_per10)
            gain[j[ok]]=.999-1.001*finish[ok]*for_details[ok]/op[ok]
        assert_close(gain,x["net"+str(h)])
        counted+=np.isfinite(gain).sum()
        print("candles",h,int(np.isfinite(gain).sum()),flush=True)
    archive=json.loads((OUT/"strips.json").read_text(encoding="ascii"))
    cfg=json.loads((OUT/"strip_config.json").read_text(encoding="utf8"))
    length=cfg["before"]+cfg["after"]+1
    assert len(archive)==cfg["blocks"]
    scanned=0;errs=[]
    for data in archive:
        a=np.frombuffer(gzip.decompress(base64.b64decode(data)),dtype="<f4").reshape(-1,length,9)
        part=x.iloc[scanned:scanned+len(a)]
        assert np.isfinite(a).all() and np.allclose(a[:,cfg["before"],3],100.,rtol=0,atol=.0001)
        start=cfg["before"]
        for h in [5,10,20]:
            ok=part["net"+str(h)].notna().to_numpy()
            if not ok.any():continue
            ret=.999-1.001*a[ok,start+h,3].astype(float)/a[ok,start+1,0]
            err=np.abs(ret-part["net"+str(h)].to_numpy()[ok])
            errs.append(float(err.max()))
        scanned+=len(a)
    assert max(errs)<.00002 and scanned==len(x)
    return dict(charts=scanned,repriced_outcomes=int(counted),max_chart_error=max(errs),distributions=len(review.table))


def check_tables(q):
    early=csv("discovery")
    first=choose(early).query("admit").drop_duplicates("h")
    expected=locked()
    after=csv("postcheck_selection")
    for rows in [first,after]:
        assert dict(zip(rows.h,rows.key))==expected
    annual=csv("walk_choices")
    assert (annual.last_seen<annual["first"]).all()
    assert annual[annual.h==20].key.eq(FOCUS).all()
    primary=csv("primary")
    official=csv("quality").query("policy=='confirmed_step'")
    profiles=csv("profiles").query("category=='all'")
    allcases=pd.read_parquet(OUT/"cases.parquet")
    stress=csv("stress")
    daily=csv("daily")
    assert len(daily)==len(SPANS)*len(q.keys)*len(HORIZONS)*2
    for span in SPANS:
        for h in HORIZONS:
            for name,gate in [(FOCUS,"daily"),("mirror","dual"),("inverse","inverse")]:
                ix=q.times(span,h) if gate=="daily" else windows(q,span,h,gate)
                if not len(ix):continue
                v=q.calc(ix,h,[name]).iloc[0]
                b=official.query("period==@span & h==@h & key==@name & gate==@gate").iloc[0]
                assert_close([v.obs,v.net,v.win,v.down,v.random,v.dates,v.payoff],[b.n,b.net,b.win,b.down,b.random,b.dates,b.payoff])
                z=stress.query("period==@span & h==@h & key==@name & clock==@gate").iloc[0]
                assert_close([z.net,z.win,z.random],[b.net,b.win,b.random])
                if gate=="daily":
                    cases=allcases[(allcases.method=="volume")&allcases.t.isin(ix)]
                    r=cases.groupby("t")["net"+str(h)].mean().mean()
                    assert_close(v.net,r)
                    if h==20:
                        r=profiles[profiles.period==span].iloc[0]
                        assert_close([v.net,v.win,v.random],[r.net,r.win,r.random])
                else:
                    a=primary.query("period==@span & h==@h & key==@name & method=='spaced'").iloc[0]
                    assert_close(a.net,v.net)
                    if h==20 and span in ("full","old"):
                        cases=allcases[(allcases.method==name)&allcases.t.isin(ix)]
                        assert_close(v.net,cases.groupby("t").net20.mean().mean())
    assert len(csv("独立看空信号明细"))==len(allcases)
    assert len(csv("截至档案末日逐股状态"))==len(q.m.names)
    last=allcases.query("method=='volume' and last_mature")
    assert len(last)==5 and last.net20.gt(0).all()
    assert len(csv("latest"))==10 and allcases[allcases.t==q.m.end-1].net20.isna().all()
    for name in ["index","replay"]:
        f=(OUT/(name+".html")).read_text(encoding="utf8")
        assert "/*PAYLOAD*/" not in f and "/*LOGIC*/" not in f
        assert "<script src" not in f and "connect-src 'none'" in f
    return dict(states=len(q.keys),time_spans=len(SPANS),horizons=list(HORIZONS),
                ranked_again_same=True,annual_choices=len(annual),summary_lines=len(daily))


def main():
    q=Samples(revised=True)
    flags=check_keys(q)
    print(flags,flush=True)
    report=dict(**flags,**reconcile(q),**check_tables(q),verified=True)
    summary("verified",report)
    print(report,flush=True)


if __name__=="__main__":main()
