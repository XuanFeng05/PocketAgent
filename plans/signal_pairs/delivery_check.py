"""Verify the two directions, the two bases of valuation, CSV rows and all offline trade slices."""
import base64,json,gzip
from pair_data import np,pd,OUT,Tape,frame,save_json,LONG,SHORT
from pair_engine import profit
from query_pairs import query


def page(name):
    text=(OUT/(name+".html")).read_text(encoding="utf8")
    assert "<script src" not in text and "connect-src 'none'" in text
    assert "/*PAYLOAD*/" not in text
    i=text.index("const D=")+len("const D=")
    return json.JSONDecoder().raw_decode(text,i)[0]


def check():
    tape=Tape()
    index=page("index")
    d=pd.DataFrame(index["stats"])
    report=frame("多空分开统计")
    assert len(d)==len(report)
    np.testing.assert_allclose(report["笔均净收益"],d.net,atol=1.e-8,equal_nan=True)
    for field,key in [("等反向","reverse"),("多20空60","asym")]:
        z=frame(field+"_双向")
        for name,mode,side,label in [("只开多","long",1,"多单"),("只开空","short",-1,"空单")]:
            single=frame(field+"_"+name)
            pd.testing.assert_frame_equal(single,z[z["方向"]==label].reset_index(drop=True))
            b=d.query("period=='full' & rule==@key & mode==@mode")
            for scope,mask in [("closed",single["状态"].eq("已平仓")),
                               ("live",single["状态"].isin(["期末估值","末次报价估值"])),
                               ("marked",single["净收益"].notna())]:
                sel=single[mask]
                ref=b[b["view"]==scope].iloc[0]
                np.testing.assert_allclose([len(sel),sel["净收益"].mean(),(sel["净收益"]>1.e-12).mean()],
                        [ref.n,ref.net,ref.win],rtol=0,atol=1.e-8)
    book=page("replay")
    count=0;totals={}
    for code,(symbol,name,meta,raw) in book["symbols"].items():
        obj=json.loads(gzip.decompress(base64.b64decode(raw)))
        s=tape.symbols.index[tape.symbols.symbol==symbol][0]
        a=tape.bars[s]
        px=np.frombuffer(base64.b64decode(obj["px"]),dtype="<f4")
        assert len(px)==len(book["calendar"])
        for values,op in zip(obj["trades"],obj["price"]):
            x=dict(zip(book["cols"],values))
            key=book["rule"][x["rule"]]
            mask=LONG if x["side"]==1 else SHORT
            assert a["signal"][x["signal"]]&mask
            assert x["entry"]==x["signal"]+1 and a["op"][x["entry"]]==op
            assert x["repeat"]==sum(1 for t,m in obj["events"] if x["entry"]<=t<x["stop"] and m&mask)
            if x["net"] is not None:
                end=x["mark"]
                last=a["op"][end] if x["style"]=="开盘" else a["cl"][end]
                assert abs(profit(x["side"],last/op)-x["net"])<1.e-8
                totals.setdefault((key,x["side"]),[]).append(x["net"])
            count+=1
    for (rule,side),out in totals.items():
        r=d.query("period=='full' & view=='marked' & rule==@rule & side==@side & mode=='switch'").iloc[0]
        assert len(out)==r.n and abs(np.mean(out)-r.net)<1.e-8
    before=query(tape,"002290","switch","reverse","2024-11-12")
    after=query(tape,"002290","switch","reverse","2024-11-13")
    assert before["active"]=="持多" and before["conditional_reversal"]
    assert after["active"]=="持空" and not after["conditional_reversal"]
    assert before["legs"][-1]["status"]=="marked"
    assert after["legs"][-2]["status"]=="closed"
    result=dict(symbols=len(book["symbols"]),replays=count,reports=len(d),ok=True)
    print(result)
    save_json("checked_delivery",result)


if __name__=="__main__":check()
