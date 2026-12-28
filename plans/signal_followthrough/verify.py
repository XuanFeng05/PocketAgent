"""Reconciliation across the vector study, per-symbol engine and offline report."""
import json,base64,gzip
from frozen import BLOCK
from candle_archive import PACK
from frozen import Tape,OUT,PAIR,MODES,load_batch,read,doc,np,pd,VALID,BUY,SELL,SHORT_OK
from follow import all_outcomes,CAT
from catalogue import BASE
from fixed_comparison import locked,periods
from playthrough import LIVE,paired_check
from bundle_data import KEYS
from discovery import choose


def decode(stem):
    text=(OUT/(stem+".html")).read_text(encoding="utf8")
    assert "<script src" not in text and "connect-src 'none'" in text
    marker="const D="
    return json.JSONDecoder().raw_decode(text,text.index(marker)+len(marker))[0]


def replay_details(tape):
    ui=decode("review")
    expected=read("live_risk").query("view=='marked' & period=='full'").set_index("key")
    where={s:i for i,s in enumerate(tape.symbols.symbol)}
    acc={key:[] for key in KEYS}
    future={(key,h):[] for key in KEYS for h in (5,10,20)}
    candles=0
    for code,(sym,_,known,record) in ui["series"].items():
        v=tape.bars[where[sym]]
        member=json.loads(gzip.decompress(base64.b64decode(record)))
        prices=np.frombuffer(base64.b64decode(member["prices"]),"<f4")
        index=member["indices"]
        bars=np.frombuffer(base64.b64decode(member["candles"]),dtype=PACK)
        assert len(prices)==len(index)==len(bars)
        assert np.array_equal(bars["flags"],v["flag"][index])
        q=(bars["flags"]&VALID)>0
        assert np.array_equal(bars["c"]>0,q)
        assert (bars["l"][q]>0).all() and (bars["volume"][q]>0).all()
        assert (bars["h"]>=np.maximum(bars["o"],bars["c"])).all()
        assert (bars["l"]<=np.minimum(bars["o"],bars["c"])).all()
        np.testing.assert_allclose(bars["o"][q]/bars["c"][q],
            v["op"][index][q]/v["cl"][index][q],atol=1.e-5,rtol=1.e-4)
        candles+=int(q.sum())
        seen=set(index)
        np.testing.assert_allclose(prices,np.where((v["flag"][index]&VALID)>0,v["cl"][index],0.),rtol=1.e-6)
        for row,price in zip(member["rows"],member["op"]):
            key=KEYS[row[0]]
            assert price==v["op"][row[2]]
            out=v["op" if row[7]=="open" else "cl"][row[3]]
            net=out*.999/(1.001*price)-1 if row[1]>0 else .999-out*1.001/price
            assert abs(net-row[9])<1.e-8
            acc[key].append(net)
            obj=dict(zip(ui["fields"],row))
            assert row[2]-20 in seen
            assert min(row[3]+20,len(v)-1) in seen
            for h in (5,10,20):
                u=row[3]+h
                gain=obj["f"+str(h)]
                crossed=(v["flag"][row[3]+1:u+1]&BLOCK).any()
                if obj["status_name"]!="已平仓" or u>=len(v) or not (v["flag"][u]&VALID) or crossed:
                    assert gain is None
                else:
                    assert abs(gain-(v["cl"][u]/out-1.))<1.e-9
                    future[key,h].append(gain)
    for r in ui["post"]:
        group=future[r["key"],r["h"]]
        assert len(group)==r["trades"]
        assert abs(np.mean(group)-r["price"])<1e-8
    for k,values in acc.items():
        assert len(values)==expected.loc[k,"n"]
        assert abs(np.mean(values)-expected.loc[k,"net"])<1.e-9
    return len(ui["series"]),sum(map(len,acc.values())),candles,sum(map(len,future.values()))


def check_study(tape):
    combined=read("results")
    assert len(combined)==len(CAT)*7
    assert len(combined)==len(read("固定开仓全部试验"))
    assert (combined.n>=combined.used).all()
    np.testing.assert_allclose(combined.delta,combined.gain-combined.cost,rtol=0,atol=1e-10)
    assert locked()=={k:v["key"] for k,v in choose(read("discovery")).items()}
    walk=read("walk")
    assert all(int(r.last_seen[:4])<r.year for r in walk.itertuples())
    scores=read("risk_folds")
    assert (scores["last"]<scores["first"]).all()
    assert scores.auc.between(0,1).all()
    total=0
    for side in [1,-1]:
        b=load_batch(side)
        arr=all_outcomes(side);base=arr[BASE[side]]
        for key,v in arr.items():
            assert np.isfinite(v["net"]).all() and np.isfinite(v["dd"]).all()
            assert (v["mae"]<=np.minimum(v["net"],0.)+1.e-12).all()
            assert (v["adverse"]<=v["mae"]+1.e-6).all()
            active=v["entered"]
            assert (v["net"][~active]==0).all() and (v["days"][~active]==0).all()
            assert (v["day"][active]>=2).all() and (v["day"]<=60).all()
            sell=v["sale"]
            for style,field in [(1,"o"),(2,"c")]:
                idx=np.flatnonzero(sell==style)
                day=v["day"][idx]
                np.testing.assert_allclose(v["ratio"][idx],b[field][idx,day],atol=1.e-11)
            idx=np.flatnonzero(sell==3)
            if len(idx):
                day=v["day"][idx]
                assert (v["ratio"][idx]<=b["h"][idx,day]+1.e-8).all()
                assert (v["ratio"][idx]>=b["l"][idx,day]-1.e-8).all()
            total+=len(active)
        print("fixed",side,len(arr),flush=True)
    return total


def main():
    tape=Tape()
    n=check_study(tape)
    d=pd.read_parquet(OUT/"replay.parquet")
    observed=paired_check(tape,d)
    groups=d.groupby(["period","key","s"])
    prev=groups.stop.shift()
    assert (d.entry>prev.fillna(0)-(groups["style"].shift()=="open").astype(int)).all()
    live=read("live_risk").query("view=='marked'")
    planned=read("replay").query("view=='marked'")
    test=live.merge(planned,on=["period","key","side"],suffixes=("","_prev"),validate="one_to_one")
    for k in ["net","win","n","loss20","median"]:
        np.testing.assert_allclose(test[k],test[k+"_prev"],rtol=0,atol=1.e-10)
    assert len(decode("index")["summary"])==len(read("results"))
    count,rows,candles,marks=replay_details(tape)
    report=dict(verified=True,executions=n,overlap_checks=observed,chronological_rows=len(d),
                rules=len(CAT),stock_charts=count,records=rows,candle_count=candles,exit_marks=marks)
    doc("verified",report)
    print(report)


if __name__=="__main__":main()
