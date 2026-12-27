"""Fail-closed reconciliation between the frozen buys, every replay, the reports and the raw quotes."""
from tape import OUT,H,HERE,np,pd,json,DIGEST,COST,drawdown
from evaluate import Ledger
from rules import LOOKUP
import base64,gzip


def read(name):return pd.read_csv(OUT/(name+".csv"))


def check_summary(metrics,linked):
    """Guard against drift between the human-readable table and the current run."""
    doc=(HERE/"README.md").read_text(encoding="utf8")
    entries=[row for row in doc.splitlines() if row.startswith("| ")][1:]
    names="hold20 tp5 tp10 tp15 tp20 sl10 box15_10 tr10_8 trailstop10_8 userATR".split()
    assert len(entries)==len(names)
    stats=metrics.query("period=='full' & order=='low_first'").set_index("rule")
    for key,row in zip(names,entries):
        b=stats.loc[key]
        cells=[cell.strip() for cell in row.split("|")[2:-1]]
        rate=linked.loc[(key,"low_first","full")].drawdown
        expected=[f"{v:.2%}" for v in [b.win,b.ret,b.dd,b.maxdd,rate]]+[f"{b.average_days:.2f}"]
        assert cells==expected,(key,cells,expected)


def verify():
    ledger=Ledger();a=ledger.t
    assert len(ledger.y)==10403 and ledger.active.sum()==10351
    assert int(ledger.priced.sum())==10175
    assert read("rules").key.tolist()==list(LOOKUP)
    table=np.load(OUT/"daypaths.npz")
    events=read("events")
    keys=table["keys"].tolist()
    assert len(keys)==len(set(keys))==368
    src=json.loads((OUT/"replays.json").read_text(encoding="utf8"))
    rec=np.dtype([("net","<f4"),("day","u1"),("reason","u1"),("style","u1"),("signal","u1"),("locked","u1")])
    observed=read("linked").set_index(["rule","order","period"])
    marked=np.where(a["active"],a["valuation"]*COST-1.,0.)
    index=np.arange(len(ledger.y))
    cases=0
    error=0.
    for order in ["low_first","high_first"]:
        daily=table["paths" if order=="low_first" else "high"]
        for k,key in enumerate(keys):
            data=src.get(key+"_"+order) or src[key+"_low_first"]
            r=np.frombuffer(gzip.decompress(base64.b64decode(data)),dtype=rec)
            assert len(r)==len(ledger.y)
            assert np.array_equal(r["day"]>0,a["active"])
            assert np.all((r["day"]>=2)|~a["active"]) and np.all(r["day"]<=20)
            assert np.all(r["signal"]<=r["day"])
            assert np.all((r["signal"]==0)|(r["day"]>r["signal"])|np.isin(r["reason"],[0,2,3,4,5,6,20]))
            assert not np.any((r["day"]<H)&(r["reason"]==0))
            raw=r["net"].astype(float)
            assert np.all(raw[~a["active"]]==0)
            cash=r["day"][None,:]<=np.arange(1,21)[:,None]
            path=np.where(cash,raw,marked)
            merged=ledger.mean(path).T
            err=np.max(np.abs(merged-daily[k]))
            assert err<1e-6,(key,order,err)
            error=max(error,err)
            t=r["day"].astype(int)-1
            executed=(r["reason"]>1)
            assert np.all(a["quoted"][t[executed],index[executed]])
            assert np.all((r["style"][executed]&8)==0)
            # Tick or open prices must lie inside the observed candle, apart from
            # sub-tick representation and float32 serialization tolerance.
            value=(raw[executed]+1)/COST
            lo=a["l"][t[executed],index[executed]]
            hi=a["h"][t[executed],index[executed]]
            if not (np.all(value>=lo-1e-6) and np.all(value<=hi+1e-6)):
                raise AssertionError((key,order,float(np.max(value-hi)),float(np.max(lo-value))))
            for period in ("full","old","recent"):
                x=merged[events["is_"+period]]
                ref=observed.loc[(key,order,period)]
                np.testing.assert_allclose([x[:,-1].mean(),drawdown(1+x,axis=1).max()],
                                           [ref.mean_return,ref.max_window],atol=1.e-6,rtol=0)
            cases+=len(r)
    print("All exit candles and daily marks checked",cases,flush=True)
    primary=read("metrics")
    check_summary(primary,observed)
    active=primary.query("rule=='hold20' & period=='full' & order=='low_first'").iloc[0]
    np.testing.assert_allclose([active.ret,active.dd,active.maxdd,active.priced_ret,active.priced_win],
                                [.058331,.088918,.310995,.058733,.645869],rtol=0,atol=.000001)
    assert active.residual==410
    checks=read("path_audit")
    assert checks.observations.sum()==353702 and checks.max_error.max()<1.e-7
    micro=read("minute_summary")
    assert (micro.n>0).all() and (micro.events>0).all() and micro.rule.is_unique
    long_core=read("cap_metrics")
    for period in ("full","old","recent"):
        equal=long_core.query("period==@period & rule=='hold20' & sample=='matched'")
        np.testing.assert_allclose(equal.base,equal.base.iloc[0],rtol=0,atol=1.e-10)
        np.testing.assert_allclose(equal.query("cap==20").base,equal.query("cap==20").ret,rtol=0,atol=1.e-10)
        duration=read("extensions").query("period==@period & sample=='matched' & rule=='all'")
        for z in duration.itertuples():
            cmp=equal[equal.cap==z.h]
            np.testing.assert_allclose(cmp.ret,z.ret,rtol=0,atol=1.e-10)
    splits=read("extended_effect").query("cohort in ['early','late_gain','still']")
    for (period,key,cap),q in splits.groupby(["period","rule","cap"]):
        cmp=long_core.query("period==@period & rule==@key & cap==@cap & sample=='matched' & order=='low_first'")
        np.testing.assert_allclose(cmp.delta,q.contribution.sum(),rtol=0,atol=1.e-9)
    attr=read("attribution")
    for (period,key),z in attr.groupby(["period","rule"]):
        s=observed.loc[(key,"low_first",period)].mean_return
        b=observed.loc[("hold20","low_first",period)].mean_return
        np.testing.assert_allclose(z.net.sum(),s-b,rtol=0,atol=1.e-9)
    wf=read("walk_forward_choices")
    assert (wf.last_seen<=wf.date).all() and (wf.history>=12).all()
    assert (wf.groupby(["schedule","objective","order"]).size()==44).all()
    matched=read("duration")
    details=read("duration_windows")
    assert (details.last_seen<=details.date).all() and (details.prior>=12).all()
    assert len(matched)==len(keys)*2*5*2
    assert (matched.both<=matched.better).all() and (matched.both<=matched.safer).all()
    fixed=read("fixed_windows")
    compare=details.merge(fixed.rename(columns={"day":"planned"}),on=["event","planned"],
                          how="left",suffixes=("","_fixed"),validate="many_to_one")
    for k in ["ret","dd","days"]:
        lhs="ctrl" if k=="ret" else "ctrl_"+k
        np.testing.assert_allclose(compare[lhs],compare[k+"_fixed"],rtol=0,atol=1e-10)
    primary_time=matched.query("period=='full' and order=='low_first' and rule=='tp10' and lookback==0").iloc[0]
    assert (primary_time.better,primary_time.safer,primary_time.both)==(31,37,28)
    part=read("exit_parts").set_index(["rule","order","period"])
    np.testing.assert_allclose(part.ret,observed.loc[part.index].mean_return,atol=1e-9,rtol=0)
    b=part.loc["hold20"].ret.reindex(part.index.droplevel("rule")).to_numpy()
    np.testing.assert_allclose(part.when+part.who+part.price,part.ret-b,atol=1e-9,rtol=0)
    assert np.all(part.es05>=part.worst-1e-9) and np.all(part.loss20<=part.loss15)
    assert len(read("卖点对照总表"))==len(read("单笔风险与归因"))==368*2*6
    assert len(read("相近持有期"))==len(matched)
    checks=dict(entries=len(ledger.y),date_windows=len(events),locked_entry_sha256=DIGEST,
        rules=len(keys),replay_comparisons=cases,reference_days=H*len(events),max_replay_error=error,
        scalar_comparisons=int(read("path_audit").observations.sum()),intraday_symbols=int(micro.n.min()),
        intraday_windows=int(micro.events.min()),walk_forward_choices=len(wf),
        duration_matches=len(matched),checked_duration_windows=len(details),
        cap_stress_tests=len(read("cap_stress")),all_checks=True)
    print(checks)
    (OUT/"verified.json").write_text(json.dumps(checks,indent=2),encoding="utf8")


if __name__=="__main__":verify()
