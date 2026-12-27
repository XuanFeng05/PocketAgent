"""Cross-artifact reconciliation. Does not change source data."""
from archive import np,pd,OUT,Market,HORIZONS,json
from engine import dates,Study
from market import anchors
from query import check
import sys


def load(name):
    return pd.read_csv(OUT/f"{name}.csv")


def json_report(name):
    return json.loads((OUT/f"{name}.json").read_text(encoding="utf8"))


def close(x,y,eps=1e-7):
    if not np.allclose(x,y,atol=eps,rtol=0,equal_nan=True):raise AssertionError((x,y))


def main():
    s=Study()
    m=s.m
    members=load("members_all")
    primary=load("members")
    assert len(members)==50926 and len(primary)==10403
    assert members.duplicated(["date","symbol","h"]).sum()==0
    assert [(members.entry>members.date).all(),(members.mark>members.entry).all()]==[True,True]
    px=json_report("lookup")
    totals=sum(x["size"] for x in px["events"])
    assert totals==len(members) and len(px["events"])==375
    snaps=pd.concat([load("asof_snapshots"),load("additional_asof_snapshots")],ignore_index=True)
    assert not snaps.error.notna().any() and not snaps.duplicated(["date","symbol"]).any()
    assert (snaps.date==snaps["asof"]).all() and (snaps.week<=snaps.date).all()
    focus=snaps[snaps.qualifies]
    matched=members.merge(focus,on=["date","symbol"],validate="many_to_one",suffixes=("","_site"))
    assert len(matched)==len(members)
    assert (matched["rank"]==matched.rank_site).all()
    close(matched.ema26,matched.ema26_site,eps=.0001)
    close(matched.close,matched.price,eps=.0001)
    for k in ["raw_audit","all_raw_audit"]:
        raw=json_report(k)
        assert raw["count_differences"]==raw["gate_changes"]==raw["changed_lists"]==raw["status_differences"]==raw["rank_changes"]==0
        assert raw["max_return_diff"]<1e-6
    results=pd.concat([load("baskets"),load("past_baskets")])
    risk=load("risk")
    events=load("risk_events")
    for period in ("full","old","recent"):
        for h in HORIZONS:
            starts=anchors(s.f,*dates(m,period),h,0,"dual")
            assert min(np.diff(starts))>=h
            prior=results[(results.h==h)&(results.period==period)&(results.group=="discount_q")&(results.gate=="dual")].iloc[0]
            assert len(starts)==int(prior.events)
            t=members[(members.h==h)&members.date.isin(m.days[starts])&members.status.eq("priced")]
            assert len(t)==int(prior.observed)
            g=t.assign(win=t.ret>0).groupby("date")
            close(g.ret.mean().mean(),prior.ret)
            close(g.win.mean().mean(),prior.wins)
            assert len(g)==prior.valid
            a=risk[(risk.h==h)&(risk.period==period)&(risk.group=="discount_q")&(risk.gate=="dual")].iloc[0]
            b=events[(events.h==h)&(events.period==period)&(events.group=="discount_q")&(events.gate=="dual")]
            close(a.ret,prior.ret)
            close(b.dd.max(),a.max_dd)
            if a.events==prior.events:close(a.carry,prior.carry)
            # Earlier-era clocks can have empty lists. Only check matched observations when present.
            for dt,r in zip(b.date,b.itertuples()):
                z=t[t.date==dt]
                close(z.ret.mean(),r.ret)
    # Ensure lookup logic agrees at the selection boundary and on non-events.
    checks=0
    for event in px["events"]:
        d=event["date"]
        if not event["size"]:continue
        for row in [event["rows"][0],event["rows"][-1]]:
            item=check(m,s.f,px["symbols"][row[0]],d,event["h"])
            assert item["selected"] and item["rank"]==row[1]
            checks+=1
    assert check(m,s.f,"002290","2026-10-30",20)["rank"]==60
    assert check(m,s.f,"002230","2026-11-26",20)["market_state"]=="上个窗口未走完"
    assert not check(m,s.f,"002230","2026-11-27",20)["selected"]
    order=load("orders")
    close(order.impact,order.price_gain-order.opportunity)
    curves=load("profile")
    z=curves[(curves.h==20)&(curves.group=="discount_q")&curves.eligibility.eq("all_matured")]
    for r in z.itertuples():
        c=risk[(risk.period==r.period)&(risk.h==20)&(risk.group=="discount_q")&(risk.gate=="dual")]
        close(c.iloc[0].carry,r.carry)
    proba=load("probability_events")
    assert (proba["last"]<=proba.date).all()
    training=pd.read_parquet(OUT/"online_events.parquet")
    assert (training.train_last<=training.date).all()
    assert (training.train>=12).all()
    assert load("split").query("period=='full' and gate=='dual'")["count"].eq(2000).all()
    s20=load("joint")
    assert set(s20.block)=={0,60,120,240,480}
    # Where full signal histories exist these run counts must match the requested totals.
    checkrows=s20.query("era=='full' & clock=='dual' & metric=='ret'")
    assert checkrows.draws.sum()==37000
    if "--final" in sys.argv:
        from comparison import BLOCKS,combine,summaries
        decisions=load("causal_clocks")
        assert len(decisions)==384
        assert (decisions.expected>=0).all()
        close(decisions.loc[decisions.expected.eq(0),"equiv"],0)
        orig=decisions.query("policy=='each1' & gate=='dual'")
        close(orig.equiv_diff,0)
        series=pd.read_parquet(OUT/"clock_probabilities.parquet")
        assert (series.p.between(0.,1.)).all()
        ids=["period","h","gate","policy"]
        index=decisions.set_index(ids)
        r=series.assign(value=series.p*series.carry).groupby(ids).agg(n=("p","sum"),raw=("value","sum"))
        close(r.n,index.expected.reindex(r.index))
        close(r.raw,index.sum_carry.reindex(r.index))
        table=combine()
        assert table.query("period=='full' & method=='self' & rule=='base'").draws.sum()==20000
        assert len(summaries())==12
        for size,count in BLOCKS.items():
            files=sorted((OUT/"gate_boot").glob(f"{size}-*.npz"))
            assert len(files)==(count+31)//32
            for i,file in enumerate(files):
                assert file.name==f"{size}-{i*32:06d}.npz"
                with np.load(file) as records:
                    n=records["count"];v=records["scores"]
                    assert n.shape==(min(32,count-i*32),3,2,15)
                    assert v.shape==(*n.shape,10)
                    assert np.array_equal(n[:,:,0,0],n[:,:,1,0])
                    assert (n[:,:,1,:]<=n[:,:,1,:1]).all()
                    assert np.isfinite(v[n>0]).all()
                    assert np.isnan(v[n==0]).all()
        # Independent agreement of active counts and exposure-adjusted values.
        c=table.query("period=='full' & method=='fixed' & block==120").set_index("rule")
        internal=load("internals_effect").query("period=='full' & h==20").set_index("rule")
        for left,right in [("base","all"),("joint","stress"),("with_newlow","nhnl10"),
                           ("with_deep","nhnl20"),("triple","nhnl_stress")]:
            assert c.at[left,"n"]==internal.at[right,"used"]
            close(c.at[left,"normalized"],internal.at[right,"cash"])
    info=dict(days=len(m.days),symbols=len(m.names),requests=len(snaps),unique_candidates=len(focus),
              candidate_records=len(members),market_windows=len(px["events"]),rank_queries=checks,
              verified_raw=True,verified_prices=True,verified_time_order=True,final="--final" in sys.argv)
    print(info)
    (OUT/"reconciled.json").write_text(json.dumps(info,indent=2),encoding="utf8")


if __name__=="__main__":main()
