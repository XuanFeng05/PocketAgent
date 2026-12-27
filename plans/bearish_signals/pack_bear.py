"""Write local-only HTML and human-readable CSV reports. No remote scripts or charts."""
import json,sys
from core import OUT,HERE,pd,csv,save,data,SPANS,HORIZONS

PERIOD={"full":"2011 年起","early":"2011—2018","middle":"2019—2021","late":"2022 年起",
        "recent":"最近四年","old":"1997—2010"}


def records(frame,cols=None):
    if cols:frame=frame[cols.split()]
    return json.loads(frame.to_json(orient="records",double_precision=9,force_ascii=False))


def js(name):
    return json.loads((OUT/(name+".json")).read_text(encoding="utf8"))


def render(template,payload):
    doc=(HERE/(template+".html")).read_text(encoding="utf8")
    styles=(HERE/"style.css").read_text(encoding="utf8")
    lib=(HERE/"shared.js").read_text(encoding="utf8")
    assert lib.count("/*PAYLOAD*/null")==1 and doc.count("/*SHARED*/")==1
    encoded=json.dumps(payload,ensure_ascii=False,allow_nan=False,separators=(",",":")).replace("<",r"\u003c")
    logic=(HERE/(template+".js")).read_text(encoding="utf8")
    doc=doc.replace("/*STYLE*/",styles).replace("/*LOGIC*/",logic).replace("/*SHARED*/",lib.replace("/*PAYLOAD*/null",encoded))
    (OUT/(template+".html")).write_text(doc,encoding="utf8")
    print(template,len(doc),flush=True)


def main():
    daily=csv("daily")
    meta=csv("definitions").set_index("key")
    primary=csv("primary")
    qual=csv("quality")
    d=qual[qual.policy.eq("confirmed_step")]
    chosen=d[((d.gate=="daily")&d.key.isin(["climax_q","mirror","gap20","climax"]))|
        ((d.gate=="dual")&d.key.eq("mirror"))|((d.gate=="inverse")&d.key.eq("inverse"))].copy()
    chosen["group"]=chosen.gate.map({"daily":"逐日独立","dual":"过热双门槛","inverse":"倒数图双门槛"})
    chosen["interval"]=chosen.period.map(PERIOD)
    chosen["rule"]=chosen.key.map(meta.label)
    cols=dict(interval="期间",group="观察条件",rule="筛选",key="代码",h="交易日",n="可计价笔数",dates="信号日数",
        down="下跌率",win="扣费空头胜率",net="平均空头净收益",random_win="同日随机胜率",
        random="同日随机净收益",alpha="比随机多赚",payoff="平均盈利除以平均亏损绝对值",pf="总盈利除以总亏损绝对值")
    save(chosen[list(cols)].rename(columns=cols),"主要看空方案")
    raw=daily.copy()
    raw["interval"]=raw.period.map(PERIOD)
    raw["group"]=raw.weight.map({"date":"日期等权","stock":"逐笔等权"})
    raw["n"]=raw.obs
    raw["rule"]=raw.label
    cols.update(family="指标分类",peer="同类随机净收益",style="比同类随机多赚",net_years="盈利年份",
                beat_years="跑赢同日空头年份",years="有信号年份",loss10="损失至少10%的比例")
    save(raw[list(cols)].rename(columns=cols),"全部技术状态_锁定原样本")
    block=csv("blocks")
    raw_rows=raw[raw.weight=="date"]
    focus=daily[daily.key.isin(["mirror","inverse","climax_q","climax","gap20","pool","iv99","record_up"])]
    events=csv("events")
    events=events[((events.key=="mirror")&(events.gate=="dual"))|
                  ((events.key=="inverse")&(events.gate=="inverse"))]
    subset=pd.read_parquet(OUT/"cases.parquet")
    demo=subset[(subset.last_mature)&(subset.method=="volume")]
    render("index",dict(periods=PERIOD,horizons=HORIZONS,ctx=js("snapshot"),defs=records(csv("definitions")),
        chosen=records(chosen),raw=records(raw_rows,"key period h obs dates net win random alpha style peer payoff down net_years beat_years years loss10"),
        focus=records(focus,"key period h weight obs selected dates net win down random random_win peer loss10 mean_gain mean_loss payoff pf"),
        primary=records(primary,"key period h method events obs dates net win down random random_win peer alpha style ex_best min_day max_day"),
        events=records(events,"key period date entry end h n net win random b a ib ia"),
        block=records(block[block.key.isin(["mirror","inverse","climax_q"])],"period key h clock block net_lo net_hi win_lo win_hi alpha_lo alpha_hi net_positive_years alpha_positive_years years"),
        joint=records(csv("sign_flip").query("key=='climax_q'")),
        stress=records(csv("stress").query("key=='climax_q' & clock in ['cooldown','daily']")),
        quality=records(qual.query("key=='climax_q' and gate=='daily'")),
        profiles=records(csv("profiles")),years=records(csv("yearly").query("key=='climax_q' & clock=='daily'")),
        confirm=records(csv("confirm")),timing=records(csv("timing")),close=records(csv("close_test")),
        matched=records(csv("matched")),aligned=records(csv("aligned")),same=records(csv("same_name")),
        walk=records(csv("walk")),walkyears=records(csv("walk_choices")),
        paths=records(csv("paths")),demo=records(demo,"symbol name date premium vol record opening end_price net20"),
        last=records(csv("latest"),"symbol name date premium vol record price")))


def strips():
    m=data()
    conf=js("strip_config")
    x=pd.read_parquet(OUT/"cases.parquet")
    snap=csv("snapshot")
    a=csv("calendar")
    meta=csv("action_scope")
    assert snap.symbol.tolist()==m.names.tolist()==meta.symbol.tolist()
    x["method"]=x.method.map(dict(volume=0,mirror=1,inverse=2))
    x["metadata"]=x.metadata.astype("int8")
    x["corrected"]=x.corrected.astype("int8")
    x["record"]=x.record.astype("int8")
    cols="t s method rank premium atr inv_d inv_atr vol record amount price opening end_price net5 net10 net20 net60 metadata corrected status20".split()
    v=json.loads(x[cols].to_json(orient="values",double_precision=7))
    assert len(v)==conf["n"]
    ticker=records(snap,"symbol name active price premium atr_units vol record rank alert20 alert5 mirror inverse reason")
    render("replay",dict(config=conf,market=records(a,"date n b a ib ia"),stocks=ticker,ctx=js("snapshot"),
        rows=v,cols=cols,blocks=js("strips"),cut=int(m.cut)))


if __name__=="__main__":
    if "--replay" not in sys.argv:main()
    if "--main" not in sys.argv:strips()
