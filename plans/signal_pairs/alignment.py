"""Reconcile the preceding fixed-window buy study and contrast separate limits."""
from pair_data import OUT,SOURCE,Tape,LONG,SHORT,ANCHOR,BUY,SELL,VALID,BLOCK,BUY_C,SELL_C,data,np,pd,dump
from pair_engine import profit,Path,Policy,entry_flag,run,frame_legs
from pair_study import measures
from uncertainty import segments


def original_basis(tape):
    ref=pd.read_csv(SOURCE/"members.csv")
    names={s:i for i,s in enumerate(tape.symbols.symbol)}
    raw=data()
    rows=[]
    for r in ref.itertuples():
        i=names[r.symbol];t=raw.index(r.date)
        b=tape.bars[i]
        assert b["signal"][t]&ANCHOR
        active=bool(b["flag"][t+1]&BUY)
        if active!=pd.notna(r.initial):raise AssertionError((r.symbol,r.date,r.initial))
        original=0.;adjusted=0.
        if active:
            q=b[t+1:t+21]
            if (q["flag"]&BLOCK).any():
                original=adjusted=-1.
            else:
                j=t+1+np.flatnonzero(q["flag"]&VALID)[-1]
                adjusted=profit(1,b["cl"][j]/b["op"][t+1])
                original=profit(1,raw.bar["c"][j,i]/raw.bar["o"][t+1,i])
        rows.append((r.period,i,t,active,original,adjusted))
    a=pd.DataFrame(rows,columns=["period","s","t","entered","prior","updated"])
    assert np.isclose(a.query("period=='full'").groupby("t").prior.mean().mean(),.058331,atol=.000001)
    parts=[]
    for period,g in a.groupby("period"):
        parts.append(dict(period=period,dates=g.t.nunique(),slots=len(g),filled=int(g.entered.sum()),
            initial_daily=g.groupby("t").prior.mean().mean(),updated_daily=g.groupby("t").updated.mean().mean(),
            updated_stock=g[g.entered].updated.mean(),changed=int((np.abs(g.prior-g.updated)>1.e-8).sum())))
    dump("legacy",pd.DataFrame(parts))
    print(pd.DataFrame(parts).round(5).to_string(index=False),flush=True)


def horizon(tape):
    a=pd.read_parquet(OUT/"paired.parquet",filters=[("entries","==","reverse")])
    joint=[]
    for (period,side),g in a.groupby(["period","side"]):
        x=g[g.h==20].merge(g[g.h==60],on=["s","entry","signal"],suffixes=("20","60"),validate="one_to_one")
        for h in [20,60]:
            z=x["capped"+str(h)]
            joint.append(dict(period=period,side=side,h=h,n=len(z),dates=x.signal.nunique(),
              fixed=x["fixed"+str(h)].mean(),mean=z.mean(),win=(z>1.e-12).mean(),median=z.median(),
              loss20=(z<=-.20).mean(),dates_avg=z.groupby(x.signal).mean().mean(),
              switched=x["closed"+str(h)].sum()))
    dump("aligned_caps",pd.DataFrame(joint))
    print(pd.DataFrame(joint).query("period=='full'").round(5).to_string(index=False))


def restriction(tape):
    cases=[
        Policy("ask20","开空价格测试 20",cap=20,price_test=True),
        Policy("ask60","开空价格测试 60",cap=60,price_test=True),
        Policy("noheat20","市场过热不开空 20",cap=20,sell="nohot"),
        Policy("noheat60","市场过热不开空 60",cap=60,sell="nohot"),
        Policy("strict20","严格限价 20",cap=20,strict=True),
        Policy("strict60","严格限价 60",cap=60,strict=True)]
    rows=[]
    for period in ("full","late","old"):
        lo,hi=tape.periods[period]
        store={}
        for i,arr in enumerate(tape.bars):
            path=Path(arr)
            for r in cases:
                for side in (["long","short"] if r.strict else ["short"]):
                    records,_=run(path,i,lo,hi,r,side)
                    store.setdefault((r.name,side),[]).extend(records)
        for (name,mode),records in store.items():
            frame=frame_legs(records)
            rows.append(dict(period=period,rule=name,mode=mode,**measures(frame[frame.net.notna()])))
    dump("restrictions",pd.DataFrame(rows))


def switches(tape):
    # Counts of actual same-open reversals. No legs are netted.
    d=pd.read_parquet(OUT/"legs.parquet",filters=[("period","==","full"),("mode","==","switch")])
    v=pd.read_parquet(OUT/"variants.parquet",filters=[("period","==","full"),("mode","==","switch")])
    rows=[]
    for f in (d,v):
        for k,g in f.groupby("rule"):
            part=g.sort_values(["s","entry"])
            nxt=part.groupby("s")[["side","entry"]].shift(-1)
            reverse=(part.stop==nxt.entry)&(part.side!=nxt.side)&part["style"].eq("open")
            assert not (part.stop>nxt.entry).any()
            assert not ((part.stop==nxt.entry)&~reverse).any()
            rows.append(dict(rule=k,exposure_names=part.s.nunique(),total=len(part),
                long_total=(part.side==1).sum(),short_total=(part.side==-1).sum(),
                long_to_short=(reverse&(part.side==1)).sum(),short_to_long=(reverse&(part.side==-1)).sum(),
                final_long=((part.side==1)&part.status.isin(["stale","marked"])).sum(),
                final_short=((part.side==-1)&part.status.isin(["stale","marked"])).sum()))
    dump("switches",pd.DataFrame(rows))


if __name__=="__main__":
    tape=Tape()
    original_basis(tape)
    horizon(tape)
    switches(tape)
    restriction(tape)
