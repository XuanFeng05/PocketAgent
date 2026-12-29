"""Reconcile local tables, candle overlays, transaction dates, training cutoffs and links."""
from guard_data import *
from pack_guard import BOOK,SHOW,EXAMPLES,EVENT
from guard_accounts import match_original
from pathlib import Path
import base64,hashlib,zlib,re


def original():
    q=Market()
    b=reference(q,"full")
    d=pd.read_parquet(OUT/"full_base.parquet")
    pd.testing.assert_frame_equal(d,b.tape)
    p=pd.read_parquet(OUT/"full/trades.parquet",filters=[("rule","=","base")])
    match_original(p.sort_values("s").reset_index(drop=True))
    audit=read("daily_audit")
    assert len(audit)==6 and audit.errors.max()<1.e-9
    # Verify the quote features independently from single-name histories.
    f=pd.read_parquet(OUT/"full_features.parquet")
    u=pd.read_parquet(OUT/"full_outcomes.parquet")
    rng=np.random.default_rng(12299)
    take=rng.choice(len(d),1500,replace=False)
    for i in take:
        r=d.iloc[i];z=f.iloc[i];s=int(r.s);t=int(r.signal);a=int(r.sold)
        assert d.score.iat[i]<=float(FLOOR)
        v=q.q.bars[s,t-60:t]
        valid=(v['flag']&VALID)!=0
        if valid.all():
            roof=np.maximum(q.range[s,t-60:t,1],np.maximum(v['op'],v['cl'])).max()
            assert z.new60==bool(q.q.bars[s,t]['cl']>roof*1.000001)
        else:assert not z.new60
        np.testing.assert_allclose(z.r5,q.q.bars[s,t]["cl"]/q.q.bars[s,t-5]["cl"]-1,atol=1.e-9)
        for horizon in [20,60]:
            bars=q.q.bars[s,a:a+horizon]
            alive=(bars['flag']&VALID)>0
            high=.10 if horizon==20 else .20
            if len(bars)<horizon or alive.sum()<.80*horizon:
                assert np.isnan(u["run"+str(horizon)].iat[i])
                continue
            hit=0
            for p0 in bars[alive]["cl"]:
                ratio=p0/r.exit_price
                if ratio>=1+high-1.e-10:hit=1;break
                if ratio<=.90+1.e-10:hit=-1;break
            assert (hit==1)==bool(u["run"+str(horizon)].iat[i])
            assert (hit==-1)==bool(u["fail"+str(horizon)].iat[i])
    for name in ("fits/training","fits/warmup"):
        f0=read(name)
        assert (f0.last_label.str[:4].astype(int)<f0.forecast_from).all()
    assert (read("walk/model_windows").apply(lambda a:int(a["last"][:4])<int(a["year"]),axis=1)).all()
    return dict(original_rows=len(d),checked_alarms=len(take),ledger_checks=int(audit.orders.sum()),
                max_error=float(audit.errors.max()))


def validate_packs():
    m=Market();d=pd.read_parquet(OUT/"full_base.parquet")
    all_=pd.read_parquet(OUT/"full/ledgers.parquet",filters=[("policy","in",SHOW)])
    act={k:v.reset_index(drop=True) for k,v in all_.groupby("policy")}
    data=json.loads((OUT/"guard_catalog.json").read_text(encoding="utf8"))
    demo=json.loads((OUT/"guard_examples.json").read_text(encoding="utf8"))
    assert len(demo["trades"])==len(EXAMPLES)
    start=m.n-len(data["dates"]);assert np.array_equal(m.days[start:],data['dates'])
    assert set(data["demo"])==set(EXAMPLES)
    loc=d.groupby("s").indices
    seen=set();events=0;choices=0;shards=0;trio=[]
    for path in BOOK.glob("*.js"):
        raw=path.read_text(encoding="utf8")
        assert raw.startswith("window.loadOverlay(") and raw.endswith(");")
        group=json.loads(raw[len("window.loadOverlay("):-2])
        original_path=PRIOR/"ticker"/path.name
        bars=original_path.read_text(encoding="utf8")
        candles=json.loads(bars[len("window.stockPiece("):-2])
        shards+=1
        for text,item in group.items():
            s=int(text)
            assert s not in seen and s//data["width"]==int(path.stem)
            seen.add(s)
            if text in demo["trades"]:
                assert item==demo["trades"][text]
                assert candles[text]["candles"]==demo["prices"][text]
            ticks=zlib.decompress(base64.b64decode(candles[text]["candles"]))
            assert len(ticks)==len(data["dates"])*30
            assert len(zlib.decompress(base64.b64decode(item["volume"])))==len(data["dates"])
            indices=loc.get(s,[])
            assert len(item["rows"])==len(indices)
            for r,i in zip(item["rows"],indices):
                events+=1
                assert r["t"]+start==d.signal.iat[i]
                assert r["actions"]["base"][0]+start==d.sold.iat[i]
                if data["dates"][r["t"]]==EVENT and r["breakout"] and r["lock"] and r["feat"][1]<1 and not r["initial"]:
                    trio.append(m.symbol[s])
                for k,table in act.items():
                    assert (k in r["actions"])==(k=="base" or bool(table.chosen.iat[i]))
                    if k not in r["actions"]:continue
                    choices+=1
                    out,close,price,back,purchase,ratio=r["actions"][k]
                    a=int(table.out.iat[i]);b=int(table.back.iat[i])
                    assert (back+start if back is not None else m.n)==b
                    if out is not None:
                        assert out+start==a and close==table.close.iat[i] and a<b
                        assert abs((m.c[a,s] if close else m.o[a,s])-price)<1.e-5
                    else:assert a==b
                    assert abs(purchase-(m.o[b,s] if b<m.n else m.c[-1,s]))<1.e-5
                    assert abs(math.expm1(table.delta.iat[i])-ratio)<1.e-6
    assert sorted(trio)==sorted(EXAMPLES[:3])
    assert events==len(d) and len(seen)==data["count"]
    assert len(read("逐股对照"))==len(seen)
    return dict(accounts=len(seen),shards=shards,windows=events,actions=choices,trio=trio)


def links():
    note=(OUT/"结论.md").read_text(encoding='utf-8-sig')
    page=(OUT/"index.html").read_text(encoding='utf8')
    refs=set(re.findall(r"\]\(([^)]+)\)",note)+re.findall(r'href="([^"]+)"',page))
    for src in refs:
        if src.startswith("https://"):continue
        assert (OUT/src).exists(),src
    assert not re.search(r"(?<![A-Za-z])(?:nan|inf)%",note,re.I)
    assert not re.search(r'<script[^>]+src="https?',page)
    return len(refs)


def optional_checks():
    # Cross-check the discounted buys with the original sell price. Open limits
    # are set at the preceding close. Keep expired orders out of closed returns.
    book=read("discount/summary")
    count=0
    for name in ("early","dev","late","full"):
        a=book.query("period==@name and rule=='turn10' and group=='break'").iloc[0]
        d=read("discount/"+name+"_fills")
        assert len(d)==a.orders and d.closed.sum()==a.chosen
        assert (d.sold<d["fill"]).all() and (d["fill"]<d.back).all()
        assert (d.new_px<np.minimum(.9*d.exit_price,1.01*d.last_close)*(1.-1.e-6)).all()
        assert a.down10_lost==0 and a.up20_new==0
        assert ((d.closed & (d.change>=.20-1.e-10)).sum()==a.up20_saved)
        count+=len(d)
    times=OUT/"minutes/measure.csv"
    if not times.is_file() or read("minutes/measure").empty:return dict(discount_checks=count)
    tape=read("minutes/observations")
    good=tape.query("case and state=='complete'")
    x=read("minutes/measure").query("sample=='eligible' and clock=='m1500'").iloc[0]
    assert x.n==len(good) and x.free==good.clock_free.sum()
    np.testing.assert_allclose(good.end/good.open,1.+good.m1500,atol=1.e-9)
    np.testing.assert_allclose(1.+good.m1500,(1.+good.m1455)*(1.+good.last5),atol=1.e-9)
    assert abs(good.m1500.mean()-x.avg)<1.e-9
    return dict(discount_checks=count,minute_checks=len(good))


def numbers():
    for stage in ["full","early","dev","late"]:
        a=read(stage+"/paired").set_index("rule")
        for k in [10,20,50]:
            assert (a[f"up{k}"]==a[f"up{k}_before"]-a[f"up{k}_saved"]+a[f"up{k}_new"]).all()
        assert np.all((a.protection-1)<1.e-9) and np.all((a.keep10-1)<1.e-9)
        fam=read(stage+"/family")
        assert len(fam)==6
        np.testing.assert_allclose(holm(fam.p.fillna(1).to_numpy()),fam.p_holm,atol=1.e-10)
    return 4


if __name__=="__main__":
    with study_command(OUT):
        results=original()
        print(results,flush=True)
        results.update(validate_packs(),links=links(),periods=numbers())
        results.update(optional_checks())
        write("checked",results)
        print(results,flush=True)
