"""Local research report, with prices and statistics embedded only in ignored outputs."""
from market_gates import *
from index_checks import get_indices
from pacing import NAMES


def records(x,digits=9):
    return json.loads(x.to_json(force_ascii=False,orient="records",double_precision=digits))


def arrays(x,digits=7):
    return json.loads(x.to_json(force_ascii=False,orient="values",double_precision=digits))


def export(q,frame,days):
    trading=frame.query("period=='test' and side==1").copy()
    loc=trading.s.to_numpy();t=trading.signal.to_numpy()
    cols=pd.DataFrame({"股票":trading.symbol,"名称":q.stocks.name.to_numpy()[loc],"信号日":trading.date,
        "来源":np.array(["原始","短期补报","有条件延长"])[trading.source],
        "次开日":q.days[trading.entry],"计价日":q.days[trading.mark],
        "计价":np.where(trading.execution=="open","开盘",np.where(trading.execution=="close","收盘","末端估值")),
        "实际持有日数":trading.days,"原策略净收益":trading.net,"同期市场":trading.market,"普通市场":trading.normal,
        "择时差额":trading.timing,"选股差额":trading.selection,
        "相似股票":trading.near,"同类额外差":trading.net-trading.near,"同股其它日期":trading.own_clock,
        "市场EMA26下方占比":days.below.to_numpy()[t],"当日上涨比例":days.inc.to_numpy()[t],
        "双重超跌":days.gate.to_numpy()[t],"通过80%":days.below.to_numpy()[t]>=.80,
        "持有期最差浮动":trading.worst,"市场有效数":trading.names})
    cols.rename(columns={"同股其它日期":"同股同年份所有可比日期"},inplace=True)
    save(cols.sort_values(["信号日","股票"]),"逐笔多头归因")
    day=read("entry_days").query("period=='test' and side==1").copy()
    z=day.signal.to_numpy(int)
    daily=pd.DataFrame({"信号日":day.date,"行情段序号":day.cluster+1,"股票数":day.n,
         "EMA26下方比例":days.below.to_numpy()[z],"上涨比例":days.inc.to_numpy()[z],"深折价比例":days.b.to_numpy()[z],
         "3ATR下偏比例":days.a.to_numpy()[z],"双重超跌":days.gate.to_numpy()[z],
         "通过80%":days.below.to_numpy()[z]>=.8,"当组均值":day.net,"市场篮子":day.market,"市场常态":day.normal,
         "择时差额":day.timing,"选股差额":day.selection,"正收益股票比例":day.win})
    save(daily,"多头开仓日")
    cc=read("capital")
    tab=cc.query("period=='test' and slots==5 and cost==.001")
    y=read("replay").query("period=='test' and case=='switch'").set_index("key")
    rows=[]
    for r in tab.itertuples():
        active=y.loc[r.key]
        rows.append({"择时规则":LABELS[r.key],"账户批次":r.batches,"资金年化":r.annual,"最大回撤":r.mdd,
              "空仓日占比":r.no_buy,"峰值日":r.peak,"回撤谷底":r.trough,
              "逐股交易数":active.n,"笔均收益":active.net,"交易胜率":active.win,"逐股日期等权均值":active.date_net,
              "减少亏损笔数":active.skip_loss,"减少盈利笔数":active.skip_win,"补进笔数":active.added})
    save(pd.DataFrame(rows),"择时开关对照")
    daily_breadth=days[["date","n","below","b","a","inc","gate","net","m_1_20"]].copy()
    daily_breadth.columns=["日期","有效股票","低于EMA26占比","折价超过10%占比","下偏超过3ATR占比",
               "上涨占比","双重超跌","净新高率","次开至第20日市场净收益"]
    daily_breadth["通过80%"]=daily_breadth["低于EMA26占比"]>=.8
    save(daily_breadth,"逐日市场温度")
    return daily


def bundle():
    q=Study();days=read("market_daily");data=pd.read_parquet(OUT/"attributed.parquet")
    export(q,data,days)
    db=dict(periods=TITLES,gates=LABELS,paces=NAMES,dates=q.days.tolist())
    for key,src in [("summary","summary"),("bounds","intervals"),("controls","controls"),("fixed","fixed"),
        ("matching","layer_controls"),("episodes","wave_gaps"),("finite","capital"),
        ("sample","sample5"),("thresholds","thresholds"),("regimes","regimes"),
        ("funded","funded_attribution"),("cap","capacity"),("frequency","pace"),("sparse","pace_random"),
        ("table","entry_table"),("index","indices"),("events","entry_days"),("waves","waves"),
        ("drop","leave_wave"),("delay","delay"),("live","replay"),("effects","day_tests"),
        ("replica","clock_shifts"),("bridge","capital_bridge"),("group","composition"),
        ("hold","matched_capital"),("risk","exposure_normalized"),("session","session_risk"),("years","by_year")]:
        f=read(src)
        if "side" in f and key!="summary":f=f[f.side==1]
        if key=="summary":f=f[(f.scope=="priced")|((f.side==1)&(f.weight=="trade"))]
        if key=="bounds":f=f[f.block.astype(str).isin(["120","wave"])]
        if key=="matching":f=f[f.control.isin(["near","style","dip_out","near_tight"])]
        if key=="finite":f=f[(f.cost==.001)&((f.slots==5)|f.key.isin(["always","weak80"]))]
        if key=="cap":f=f[f.slots==5]
        if key=="frequency":f=f[(f.cost==.001)&(f.method.isin(["none","gap4","gap2","gap5","once","up","less","half"]))]
        if key=="effects":f=f[f.scope.isin(["live","market"])]
        if key=="live":f=f[f["case"]=="switch"]
        if key=="regimes":f=f[f.field=="below"]
        if key=="events":f=f[f.period.isin(["test","full"])]
        if key=="delay":f=f[(f.scope=="trades")&(f.condition=="all")]
        if key=="replica":f=f[(f.scope=="entries")&(f.key=="always")]
        if key=="years":f=f[(f.period=="full")&(f.weight=="trade")]
        if key=="controls":f=f[f.control.isin(["broad","market","non_signals","board","style","dip","near","own_clock"])]
        db[key]=records(f)
    stocks=get_indices(q)
    start=q.span("full")[0];db["start"]=int(start)
    db["bars"]={k:arrays(a.iloc[start:][["open","high","low","close"]],3) for k,a in stocks.items()}
    db["heat"]=arrays(days.iloc[start:][["below","inc","b","a","gate","net","n","m_1_20"]])
    alerts=pd.read_parquet(OUT/"alerts.parquet")
    counts=np.bincount(alerts.t[alerts.side==1],minlength=q.T)
    db["count"]=counts[start:].tolist()
    history=pd.read_parquet(OUT/"pace_paths.parquet")
    case=read("pace_batches")
    tracks={};marks={}
    for (p,k,b,m),a in history.groupby(["period","key","bound","method"]):
        if m not in ["none","gap4"]:continue
        slug=f"{p}-{k}-{b}-{m}"
        tracks[slug]=arrays(a[["nav","market","active"]])
        launches=case[(case.period==p)&(case.key==k)&(case["bound"]==b)&(case.method==m)]
        marks[slug]=arrays(launches[["t","fill","stock","market","lane","out"]])
    db["window"]={p:q.span(p) for p in DATES}
    db["paths"]=tracks;db["marks"]=marks
    return db


def generate():
    db=bundle()
    page=(HERE/"report.html").read_text(encoding="utf8")
    style=(HERE/"report.css").read_text(encoding="utf8")
    script="\n".join((HERE/name).read_text(encoding="utf8") for name in ["report.js","rules.js","curve.js","charts.js"])
    html=page.replace("/*CSS*/",style).replace("/*SCRIPT*/",script)
    html=html.replace("/*DATA*/null",json.dumps(db,ensure_ascii=False,allow_nan=False,separators=(",",":")).replace("<","\\u003c"))
    (OUT/"index.html").write_text(html,encoding="utf8")
    print("offline",len(html),len(db["paths"]),len(db["events"]))


if __name__=="__main__":generate()
