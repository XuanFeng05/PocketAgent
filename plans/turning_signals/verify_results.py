"""Additional reconciliation of all run views, exports and price comparisons."""
from turns import *
from pairing import PERIODS
from priority import choose


def main():
    alerts=read("全部提示与反向节点")
    legs=read("两端末次配对")
    audit=obj("audit")
    assert audit["book_messages"]==len(alerts)
    expected=alerts.drop_duplicates("同向串编号",keep="last")
    assert expected.index.equals(alerts.index[alerts.是否末条])
    assert not alerts.duplicated(["证券","信号日"]).any()
    assert legs.开仓提示.equals(expected.set_index("同向串编号").信号日.reindex(legs.起串编号).reset_index(drop=True))
    assert legs.平仓提示.equals(expected.set_index("同向串编号").信号日.reindex(legs.止串编号).reset_index(drop=True))
    assert (legs.净收益.notna()==legs.两端可计价且无隔离).all()
    assert (legs.止串编号==legs.起串编号+1).all()
    for side in [1,-1]:
        turn=alerts[alerts.方向==("买" if side>0 else "卖")]
        expected=turn.命中局部转折.eq(True).sum()
        d=read("coverage")
        assert expected==d[(d.period=="full")&(d.rule=="balanced")&(d.side==side)].touches.iloc[0]
    time=read("timing");checks=read("run_sensitivity");curve=read("reminders")
    grouped=read("matched");own=read("own_waves");orders=read("second");rank=read("priority_training")
    assert len(rank)==46
    for k,s in SIDES.items():
        assert choose(rank[rank.side==k])[0]==obj("priority_lock")[s]
    for period in PERIODS:
        for side in (1,-1):
            def part(a):return a[(a.period==period)&(a.side==side)]
            c=part(curve);a=part(time);local=a[a.scope=="repeat"].iloc[0]
            target=part(checks).query("rule=='balanced' and criterion=='primary'").iloc[0]
            assert (c.groups==local.n).all() and c.reached.is_monotonic_increasing
            np.testing.assert_allclose(c.iloc[-1].rate,local.hit,atol=1.e-12)
            assert c.iloc[-1].reached==target.hits
            assert target.groups==local.n
            np.testing.assert_allclose([target["first"],target["last"]],[local["first"],local["last"]],atol=1.e-12)
            g=part(grouped).query("rule=='balanced' and scope=='enhanced_repeat'").iloc[0]
            assert g.n==local.n and g.hits==target.hits
            o=part(own)
            assert (o.hit+1.e-12>=o["last"]).all() and (o.price+1.e-12>=o.hit).all()
            assert (o.n>=o["count"]).all() and (o.n>=o.confirmed).all()
            r=part(orders)
            np.testing.assert_allclose(r.better+r.lower+r.unchanged,1.,atol=1.e-12)
    for x in ("builtins","locked","repeat_lock","watch_lock","priority_lock","audit"):obj(x)
    assert (OUT/"index.html").is_file()
    web=(OUT/"index.html").read_text(encoding="utf8")
    assert "/*PAYLOAD*/" not in web and "/*SCRIPT*/" not in web and "<script src" not in web
    assert "http://" not in web and "https://" not in web
    print("All alert, period, presentation and coverage ledgers reconcile.",flush=True)


if __name__=="__main__":main()
