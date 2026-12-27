"""Package self-contained offline reports. Do not publish the private generated data."""
from tape import OUT,HERE,ENTRY,np,pd,COST,tape,original
from sell import WHY,EXEC
from rules import RULES
from extra import policies
from pathlib import Path
import json
import base64
import gzip

STAGE=dict(first="首轮",follow="联动与延迟",symmetry="反向状态")
PERIOD=dict(full="2011 年起",old="1997—2010",early="2011—2018",middle="2019—2021",late="2022 年起",recent="最近四年")
PRIORITIES=["hold20","tp5","tp10","tp15","tp20","sl10","box15_10","box20_10",
    "trailstop10_8","userATR","fast1_10","tpA6","lagger10_10","ema26","tr20_3","hot"]


def read(name):
    return pd.read_csv(OUT/(name+".csv"))


def metrics():
    frames=[]
    for phase,source in [("first","metrics"),("follow","extra_metrics"),("symmetry","symmetry_metrics")]:
        df=read(source)
        if phase!="first":df=df[df.rule!="hold20"]
        if phase=="symmetry":
            df=pd.concat([df,df.assign(order="high_first")],ignore_index=True)
        frames.append(df.assign(phase=phase))
    d=pd.concat(frames,ignore_index=True)
    d=d.merge(read("linked")[["period","order","rule","drawdown","peak","trough","window_geomean"]],
              on=["rule","order","period"],validate="one_to_one")
    assert d.groupby(["period","order"]).size().eq(368).all()
    d["group"]=d.phase.map(STAGE)
    d["interval"]=d.period.map(PERIOD)
    d["clock"]=d.order.map({"low_first":"先低后高","high_first":"先高后低"})
    return d


def chinese(df,cols,file):
    df[list(cols)].rename(columns=cols).to_csv(OUT/(file+".csv"),index=False,encoding="utf-8-sig",float_format="%.9g")


def exports(d):
    headers=dict(interval="区间",clock="日内路径",rule="规则代码",group="研究阶段",family="分类",label="卖点规则",
           n="市场窗口数",ret="每窗平均净收益",win="已买入个股胜率",priced_ret="原完整样本均收益",
           priced_win="原完整样本胜率",profit="盈利窗口比例",dd="平均窗口回撤",maxdd="最差窗口回撤",
           drawdown="逐窗串接最大回撤",peak="串接峰值日",trough="串接谷底日",stock_dd="平均个股回撤",
           stock_dd15="个股回撤超过15%的比例",risk15="窗口回撤超过15%的次数",average_days="平均持有交易日",
           delta_ret="与20日平均收益差",delta_dd="与20日平均回撤差",delta_maxdd="与20日最差回撤差",
           outperform="优于基准比例",both_n="增收且降回撤的窗口数",omitbest="去最佳改善窗口后的收益差",
           win_to_loss="由盈转亏笔数",loss_to_win="由亏转盈笔数",helped="改善笔数",hurt="变差笔数",
           stuck="受阻卖出笔数",residual="到期仍只能估值笔数",saved="改善部分贡献",
           lost_gain="受损部分代价",worst="最差窗口末收益",worst_dip="最深相对初始下跌")
    chinese(d,headers,"卖点对照总表")
    chinese(d[d.rule.isin(PRIORITIES)&d.order.eq("low_first")],headers,"重点方案")
    l=read("cap_metrics")
    l["interval"]=l.period.map(PERIOD)
    l["clock"]=l.order.map({"low_first":"先低后高","high_first":"先高后低"})
    l["study"]=l["sample"].map({"matched":"相同成熟窗口","spaced":"共同剔除重叠"})
    chinese(l,dict(interval="区间",clock="日内路径",rule="代码",label="规则",study="比较口径",
            cap="最长天数",events="可用窗口数",base="配对20日净收益",ret="方案均收益",delta="收益差",win="个股胜率",
            days="平均持有天数",base_dd="配对20日平均回撤",dd="平均回撤",reference_maxdd="基准最差回撤",
            maxdd="方案最差回撤",omit_best="去掉最佳改善后收益差",worst="最差期末收益"),"期限扩展")
    ex=read("examples")
    ex["method"]=ex.rule.map(d.drop_duplicates("rule").set_index("rule").label)
    chinese(ex,dict(method="规则",symbol="股票",date="信号日",entry="买入日",opening="开盘原价",trigger="退出信号",
            exit_or_mark="卖出或估值日",raw="原价",day="交易日序号",why="原因",wait="受阻天数",execution="计价方式",
            value="规则净收益",base="持有20日净收益",delta="差额"),"案例复盘")
    short=read("duration")
    parts=read("exit_parts")
    for a in [short,parts]:
        a["method"]=a.rule.map(d.drop_duplicates("rule").set_index("rule").label)
        a["interval"]=a.period.map(PERIOD)
        a["clock"]=a.order.map({"low_first":"先低后高","high_first":"先高后低"})
    short["prior"]=short.lookback.map({0:"全部历史",12:"最近12批"})
    chinese(short,dict(interval="区间",clock="日内路径",method="规则",prior="用于估计持有天数的已完成窗口",
        n="窗口数",days="规则天数",ctrl_days="预定退出实际天数",ret="规则收益",ctrl="预定退出收益",
        delta="规则减预定退出收益",better="收益更高次数",safer="回撤更小次数",both="增收且回撤下降次数",dd="规则平均回撤",
        ctrl_dd="预定退出平均回撤",linked="规则串接回撤",ctrl_link="预定退出串接回撤",omitbest="去最佳窗口后的收益差",
        lo="收益差区间下界",hi="收益差区间上界"),"相近持有期")
    chinese(parts,dict(interval="区间",clock="日内路径",method="规则",n="已入场笔数",ret="平均净收益",
        es05="最差5%个股平均净收益",loss15="亏损至少15%的比例",loss20="亏损至少20%的比例",
        profit20="盈利至少20%的比例",worst="最差单笔",when="退出时长分布贡献",who="个股日期分配贡献",
        price="当日执行方式贡献"),"单笔风险与归因")


def records(a,cols=None):
    if cols:a=a[cols.split()]
    return json.loads(a.to_json(orient="records",double_precision=9))


def render(name,data):
    html=(HERE/(name+".html")).read_text(encoding="utf8")
    html=html.replace("/*STYLE*/",(HERE/"report.css").read_text(encoding="utf8"))
    doc=json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(",",":")).replace("<",r"\u003c")
    (OUT/(name+".html")).write_text(html.replace("/*DATA*/null",doc),encoding="utf8")
    print(name,len(doc),flush=True)


def binary(x,compress=True):
    z=x.tobytes(order="C")
    return base64.b64encode(gzip.compress(z,compresslevel=5,mtime=0) if compress else z).decode("ascii")


def package(d):
    dates=read("events")
    labels=d.drop_duplicates("rule").set_index("rule")
    series=np.load(OUT/"daypaths.npz")
    keys=series["keys"].tolist()
    t=tape()
    events=records(dates,"event date entry mark n active marked b a period is_recent is_early is_middle is_late")
    for i,row in enumerate(events):row["days"]=t["dates"][i].tolist()
    shared=dict(keys=keys,groups=STAGE,periods=PERIOD,events=events,why=WHY,exec=EXEC,
              labels={k:labels.loc[k,["family","label","phase"]].tolist() for k in keys},
              priority=PRIORITIES)
    if (HERE/"index.html").exists():
        stats=read("paired_inference")
        caps=read("cap_metrics")
        caps=caps[caps.period.isin(["full","recent","old","early","late"])]
        long=read("extensions")
        attr=read("attribution")
        minute=read("minute_summary").merge(
            pd.read_parquet(OUT/"minute_exit.parquet",columns=["rule","ambiguous_d","ambiguous_m"])
              .groupby("rule")[["ambiguous_d","ambiguous_m"]].sum().reset_index()
              .rename(columns={"ambiguous_d":"daily_count","ambiguous_m":"minute_count"}),
            on="rule",validate="one_to_one")
        late=read("extended_effect")
        late=late[(late.rule=="tp15")&(late.cap==40)]
        render("index",dict(**shared,
            metrics=records(d,"period rule order n ret win priced_ret priced_win dd maxdd risk15 stock_dd15 drawdown peak trough worst average_days profit delta_ret delta_dd delta_maxdd earlier saved lost_gain helped hurt win_to_loss loss_to_win n_early residual omitbest outperform risk_reduced both_n dominate"),
            intervals=records(stats,"period rule changed return_delta return_lo return_hi dd_lo dd_hi adjusted_return adjusted_dd min_jack best_removed"),
            pathLow=binary(series["paths"].astype("<f4"),False),pathHigh=binary(series["high"].astype("<f4"),False),
            stress=records(read("stress"),"period rule test ret win maxdd dd late_ret unknown_late mark_only"),
            minute=records(minute,"rule events n baseline daily_lo daily_hi minute_lo minute_hi daily_count minute_count"),
            attrib=records(attr,"rule period reason_id cases better worse recovered saved below15 jump stuck worst net"),
            resample=records(read("resample"),"period rule median hi under15 both"),
            walk=records(read("walk_forward")),
            duration=records(read("duration")),
            parts=records(read("exit_parts")),
            capStress=records(read("cap_stress").query("rule=='tp15'")),
            caps=records(caps,"period sample cap rule order label events ret win dd maxdd base base_dd reference_maxdd delta days omit_best worst"),
            ext=records(long,"period sample h rule events ret delta win dd maxdd days"),
            longAttribution=records(late),coverage=records(read("path_audit"))))
    if (HERE/"replay.html").exists():
        m=original()
        symbols=pd.factorize(m.symbol,sort=True)
        nameby=m.drop_duplicates("symbol").set_index("symbol").name.fillna("")
        codes=[[s, nameby[s]] for s in symbols[1]]
        tape_data=np.stack([t[k] for k in ["o","h","l","c","valuation","rawscale","limit"]],axis=-1)
        rows=np.column_stack([symbols[0],t["event"],m["rank"].to_numpy(),m.initial.fillna(0),
                t["signal_atr"]*m.initial.fillna(0),m.close,t["active"],t["terminal"],
                t["original_mean"]]).round(9).tolist()
        levels={}
        for r in [*RULES,*(q[0] for q in policies())]:
            if r.logic not in ("","mean"):continue
            if not any([r.take,r.take_atr,r.stop,r.stop_atr,r.arm,r.arm_atr,r.logic]):continue
            levels[r.key]=[r.take,r.take_atr,r.stop,r.stop_atr,r.arm,r.arm_atr,r.logic=="mean",r.wait]
        render("replay",dict(**shared,rows=rows,codes=codes,
                levels=levels,
                candles=binary(tape_data.transpose(1,0,2).astype("<f4"),False),
                executions=json.loads((OUT/"replays.json").read_text(encoding="utf8")),cost=COST))


def main():
    d=metrics()
    exports(d)
    package(d)


if __name__=="__main__":main()
