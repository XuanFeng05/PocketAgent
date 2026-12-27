"""Summaries and per-stock session strips. All generated artifacts remain outside Git."""
from pair_data import Tape,HERE,OUT,frame,np,pd,dump,VALID,BLOCK,LONG,SHORT,NORMAL
import json,base64,gzip,time,sys

UI=HERE.parent/"bearish_signals"
PERIOD={"full":"2011 年起","early":"2011—2018","middle":"2019—2021","late":"2022 年起","recent":"最近四年","old":"1997—2010"}
DEMO=["reverse","asym","cap20","cap60","soft","weak60"]
SOURCE=["legs","variants"]
EXIT_NAMES={"opposite":"反向信号","time":"时间上限","waiting":"未等到反向","waiting_quiet":"反向仍在持续","quiet":"等待结束"}
FILL={"closed":"已平仓","marked":"期末估值","stale":"末次报价估值","isolated":"复权隔离"}
STYLE={"open":"开盘","close":"收盘","mark":"估值","unknown":"隔离"}


def records(df,cols=None):
    if cols:df=df[cols.split()]
    return json.loads(df.to_json(orient="records",force_ascii=False,double_precision=9))


def output(stem,data):
    text=(HERE/(stem+".html")).read_text(encoding="utf8")
    common=(UI/"shared.js").read_text(encoding="utf8")
    css=(UI/"style.css").read_text(encoding="utf8")
    config=json.dumps(data,separators=(",",":"),ensure_ascii=False,allow_nan=False).replace("<",r"\u003c")
    doc=text.replace("/*STYLE*/",css).replace("/*LOGIC*/",(HERE/(stem+".js")).read_text(encoding="utf8"))
    doc=doc.replace("/*SHARED*/",common.replace("/*PAYLOAD*/null",config))
    (OUT/(stem+".html")).write_text(doc,encoding="utf8")
    print("html",stem,len(doc),flush=True)


def summary():
    stats=pd.concat([frame("summary"),frame("variant_summary")],ignore_index=True)
    rules=pd.concat([frame("policies"),frame("variant_policies")],ignore_index=True)
    t=stats.copy()
    mapping=dict(period="区间",mode="模拟模式",side="开仓方向",label="方案",rule="代码",view="纳入记录",
      total="开仓笔数",closed="已平仓",open_count="期末持有",unpriced="隔离无法计价",stale_count="持有中缺末价",
      n="纳入统计笔数",names="股票数",dates="信号日期数",win="胜率",net="笔均净收益",median="收益中位数",
      per_date="先同日等权再按日期平均",per_name="按股平均",med_days="持有日中位数",mean_days="持有日均值",
      p90_days="持有日90分位",loss20="亏损至少20%占比",blown="亏损达到开仓名义金额笔数",
      best="最好一笔",worst="最差一笔",by_signal="反向或延迟平仓数",deadline="时间平仓数",
      blocked="卖买受阻笔数",repeated="忽略同向提示",jump="含异常价格跳跃",borrow6="空头假设年成本6%后均值")
    t["label"]=t.rule.map(rules.set_index("name").label)
    t.period=t.period.map(PERIOD)
    t["mode"]=t["mode"].map({"long":"只开多","short":"只开空","switch":"双向切换"})
    t.side=t.side.map({1:"多单",-1:"空单"})
    t["view"]=t["view"].map({"closed":"仅已平","live":"仅未平","marked":"含期末估值"})
    dump("多空分开统计",t[list(mapping)].rename(columns=mapping))
    output("index",dict(stats=records(stats),rules=records(rules,"name label"),
         periods=PERIOD,available=DEMO,far=records(frame("endpoint_summary")),
         fixed=records(frame("paired_summary")),ci=records(frame("paired_ci")),
         risk=records(frame("risk_summary")),years=records(frame("cohorts")),old=records(frame("legacy")),
         align=records(frame("aligned_caps")),swt=records(frame("switches")),cost=records(frame("restrictions"))))


def expand(tape,z):
    a=z.copy()
    symbols=tape.symbols
    s=a.s.to_numpy()
    entry=a.entry.to_numpy()
    item=a.mark.to_numpy()
    a["股票"]=symbols.symbol.to_numpy()[s]
    a["名称"]=symbols.name.fillna("").to_numpy()[s]
    a["方向"]=a.side.map({1:"多单",-1:"空单"})
    a["信号日"]=tape.days[a.signal]
    a["开仓日"]=tape.days[entry]
    a["反向信号日"]=np.where(a.opposite>=0,tape.days[a.opposite],"")
    a["平仓或估值日"]=tape.days[item]
    a["状态"]=a.status.map(FILL)
    a["操作原因"]=a.reason.map(EXIT_NAMES)
    a["时点"]=a["style"].map(STYLE)
    a["股本资料在档"]=symbols.metadata.to_numpy()[s]
    a["忽略首日"]=np.where(a.first_repeat>=0,tape.days[a.first_repeat],"")
    a["忽略末日"]=np.where(a.final_repeat>=0,tape.days[a.final_repeat],"")
    a["平仓或估值价折合开仓100"]=a.ratio*100
    cols="股票 名称 方向 信号日 开仓日 反向信号日 平仓或估值日 状态 操作原因 时点 days net 平仓或估值价折合开仓100 repeat 忽略首日 忽略末日 wait stale 股本资料在档 jump".split()
    return a[cols].rename(columns=dict(days="持有交易日",net="净收益",repeat="忽略同向次数",
                      wait="受阻等待日数",stale="末价滞后天数",jump="跳价标记"))


def replay():
    tape=Tape()
    lo,hi=tape.periods["full"]
    frames=[]
    for name in SOURCE:
        d=pd.read_parquet(OUT/(name+".parquet"),filters=[("period","==","full"),("rule","in",DEMO)])
        a=d[d["mode"]=="switch"].sort_values(["s","rule","entry"]).drop(columns="mode").reset_index(drop=True)
        b=d[d["mode"]!="switch"].sort_values(["s","rule","entry"]).drop(columns="mode").reset_index(drop=True)
        pd.testing.assert_frame_equal(a,b)
        frames.append(a)
    d=pd.concat(frames,ignore_index=True).sort_values(["s","entry","rule"]).reset_index(drop=True)
    for key,f in [("reverse","等反向"),("asym","多20空60")]:
        view=d[d.rule==key]
        for s,title in [(1,"只开多"),(-1,"只开空"),(0,"双向")]:
            z=view[view.side==s] if s else view
            dump(f+"_"+title,expand(tape,z))
    far=pd.read_parquet(OUT/"endpoints.parquet",filters=[("period","==","full")])
    far["symbol"]=tape.symbols.symbol.to_numpy()[far.s]
    for k in ["signal","entry","first_signal","far_signal","first_stop","far_stop","next_run"]:
        a=far[k].to_numpy()
        far[k]=np.where((a>=lo)&(a<hi),tape.days[a.clip(0,hi-1)],"")
    dump("最远两端_事后对照",far)
    d["rule"]=d.rule.map({r:i for i,r in enumerate(DEMO)})
    d["status"]=d.status.map(FILL)
    d["reason"]=d.reason.map(EXIT_NAMES)
    d["style"]=d["style"].map(STYLE)
    columns="rule side signal entry opposite stop mark status style reason days net repeat wait stale jump".split()
    charts={}
    offset=np.arange(lo,hi)
    weak=np.load(OUT/"local.npy",mmap_mode="r")
    era=tape.days[lo:hi].tolist()
    t0=time.monotonic()
    for sym,part in d.groupby("s"):
        v=tape.bars[sym,lo:hi]
        a=tape.symbols.iloc[sym]
        e=part.entry.to_numpy()
        sig=v["signal"]&(LONG|SHORT|NORMAL)
        sig[weak[sym,lo:hi]]|=8
        # Chart closes use float32. Net results use the unrounded source ratios.
        px=np.where(v["flag"]&VALID,v["cl"],0.).astype("<f4")
        events=np.flatnonzero(sig)
        payload=dict(trades=json.loads(part[columns].to_json(orient="values",force_ascii=False,double_precision=10)),
                  price=tape.bars["op"][sym,e].tolist(),
                  events=np.column_stack([events+lo,sig[events].astype(int)]).tolist(),
                  px=base64.b64encode(px.tobytes()).decode("ascii"))
        encoded=gzip.compress(json.dumps(payload,ensure_ascii=False,allow_nan=False,separators=(",",":")).encode(),
                              compresslevel=3,mtime=0)
        charts[a.symbol[:6]]=[a.symbol,"" if pd.isna(a["name"]) else a["name"],bool(a.metadata),
                              base64.b64encode(encoded).decode("ascii")]
    print("packed symbols",len(charts),round(time.monotonic()-t0,2),flush=True)
    rules=pd.concat([frame("policies"),frame("variant_policies")],ignore_index=True)
    labels=rules.set_index("name").label
    output("replay",dict(lo=lo,calendar=era,cols=columns,symbols=charts,rule=DEMO,
               labels=[labels[k] for k in DEMO]))


if __name__=="__main__":
    if "--only-replay" not in sys.argv:summary()
    if "--only-main" not in sys.argv:replay()
