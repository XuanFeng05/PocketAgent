"""Prepare local-only trade charts and audit tables, without starting a web service."""
from pathlib import Path
import json,base64,gzip,sys
from frozen import OUT,HERE,Tape,pd,np,read,save,doc,VALID,PAIR
from playthrough import CAT,LIVE
from fixed_comparison import locked

UI=HERE.parent/"bearish_signals"
PERIODS={"full":"2011 年起","early":"2011—2018","middle":"2019—2021","late":"2022 年起",
         "recent":"最近四年","test":"2019 年起","old":"1997—2010"}
KEYS=["L20","until_26","recover0_40","recover0_60","L30","r30_50","r30_60",
      "S60","sprofit20","net20_40","net15_60","clock_high_20"]
TITLES={k:p.label for k,p in CAT.items()}
TITLES.update(L20="原多单 · 20 日",L30="多单 · 30 日",L40="多单 · 40 日",L60="多单 · 60 日",
    S60="原空单 · 60 日",S20="空单 · 20 日",S40="空单 · 40 日",until_26="多单 · 26 日",
    until_35="多单 · 35 日",recover0_40="20 → 40 日 · 回本退出",recover0_60="20 → 60 日 · 回本退出",
    r25_45="25 → 45 日 · 回本退出",r30_50="30 → 50 日 · 回本退出",r30_60="30 → 60 日 · 回本退出",
    r35_55="35 → 55 日 · 回本退出",keep_recent_high_60="5 日收盘新高延至 60 日",
    keep_under_40="未盈利者延至 40 日",recover5_60="20 → 60 日 · 盈利 5% 退出",
    lost26_trend_40="站稳均线延至 40 日，失守则退出",clock_high_20="第 20 日仍在 EMA26 上则回补",
    clock_lose_20="第 20 日未盈利则回补",sprofit20="收盘跌 20% 回补",
    net20_40="跌 20% 或涨 40% 回补",net15_60="跌 15% 或涨 60% 回补",
    net20_50="跌 20% 或涨 50% 回补",net20_60="跌 20% 或涨 60% 回补")
LABELS=dict(opposite="原反向提示",time="预定时间",guard="达到收盘线",review="定日复查",
            protect="触及保护线",take="达到止盈线",waiting="尚未到期")
STATUSES=dict(closed="已平仓",marked="期末估值",stale="缺报估值",isolated="不可计价")


def records(df,cols=None):
    if cols:df=df[cols.split()]
    return json.loads(df.to_json(orient="records",double_precision=9,force_ascii=False))


def render(stem,payload):
    src=(HERE/(stem+".html")).read_text(encoding="utf8")
    style=(UI/"style.css").read_text(encoding="utf8")
    logic=(HERE/(stem+".js")).read_text(encoding="utf8")
    if stem=="review":
        logic=(HERE/"candles.js").read_text(encoding="utf8")+"\n"+logic
    data=json.dumps(payload,ensure_ascii=False,separators=(",",":"),allow_nan=False).replace("<",r"\u003c")
    code=(UI/"shared.js").read_text(encoding="utf8").replace("/*PAYLOAD*/null",data)
    doc=src.replace("/*STYLE*/",style).replace("/*LOGIC*/",logic).replace("/*SHARED*/",code)
    (OUT/(stem+".html")).write_text(doc,encoding="utf8")
    print(stem,len(doc),flush=True)


def clean(frame,fields,name):
    x=frame.copy()
    if "period" in x:x["period"]=x.period.map(PERIODS)
    if "side" in x:x["side"]=x.side.map({1:"多单",-1:"空单"})
    if "key" in x:x["method"]=x.key.map(TITLES)
    if "view" in x:x["view"]=x["view"].map({"marked":"含期末估值","closed":"仅已平仓","clean":"质量子集"})
    save(x[list(fields)].rename(columns=fields),name)


def exports(data,live):
    clean(data,dict(period="期间",side="方向",key="编号",label="规则",stage="研究批次",n="固定开仓数",used="模拟参与笔数",
        dates="信号日数",ret="含跳过的均值",traded="参与后均收益",ref="基准",delta="相对基准",win="实际参与胜率",
        risk="曾净亏20%占原机会比例",risk_active="曾净亏20%占实际参与比例",hard="曾净亏100%笔数",
        hard_intra="盘中估计曾净亏100%笔数",wiped="最终净亏100%笔数",loss20="最终净亏20%比例",
        ref_loss20="基准净亏20%比例",dd="单笔平均最大回撤",days="平均持有日含跳过",tail_mean="最差5%均值"),"固定开仓全部试验")
    clean(live,dict(period="区间",side="方向",key="编号",method="方案",view="范围",n="笔数",net="均收益",win="胜率",
        median="中位收益",days="平均天数",loss20="最终亏损至少20%",mae20="曾亏损至少20%",
        med_dd="单笔回撤中位数",hard="曾亏100%笔数",wiped="最终亏100%笔数",
        worst="最大单笔亏损",tail="最差5%净收益",bp_day="每占用日基点",marked="估值笔数"),"逐股连续重放")
    clean(read("length"),dict(period="区间",first="初次时间上限",limit="延长上限",n="开仓数",ref="原收益",
       ret="回本方案收益",delta="增加收益",win="胜率",loss20="最终亏损至少20%",days="平均天数",
       equal="最接近的固定上限",equal_net="接近时长均收益",excess="相对接近时长收益差"),"期限比较")


def overview():
    d=read("results");live=read("live_risk")
    exports(d,live)
    focus=list(dict.fromkeys(KEYS+["keep_recent_high_60","lost26_trend_40","admit_notdual","net20_50","keep_under_40",
                "clock_lose_20","clock_high_20","combine10_30","L40","L60","S20","S40","sprofit15"]))
    walks=read("walk")
    render("index",dict(periods=PERIODS,labels=TITLES,choices=locked(),replayKeys=KEYS,
        summary=records(d,"period key label side stage n used ret ref win delta delta_day days risk loss20 hard hard_intra dd wiped traded gain cost"),
        live=records(live),reasons=records(read("live_reasons")),dynamic=records(read("replay"),"key period view side opened n closed isolated live missed extra"),
        annual=records(read("live_years").query("key in @focus"),"year key n win ret".replace("ret","net")),
        walk=records(walks,"year side key train_n last_seen n ret ref delta risk ref_risk hard ref_hard"),walkSum=records(read("walk_summary")),
        paths=records(read("time_curve"),"period h ret win days risk loss20 dd"),length=records(read("length"),"period first limit n ret ref delta win days loss20 equal equal_net equal_days equal_win risk"),
        jit=records(read("jitter"),"period deadline cap lag decision ret delta win risk loss20 days"),
        grid=records(read("neighbors")),reasonsLong=records(read("recovery_buckets")),blends=records(read("permutation")),
        matched=records(read("random_wait")),interval=records(read("blocks").query("k==120 and key in @focus")),
        lengthStats=records(read("length_ci").query("k==120")),corrected=records(read("compare_lengths")),
        multiple=records(read("joint").query("period=='full' and key in @focus")),
        hazard=records(read("conditional")),before=records(read("calibration").query("period=='test'")),
        pressure=records(read("stress").query("period=='full' & key in @focus")),asks=records(read("ask").query("view=='marked'")),
        sample=records(read("sample"))))


def trades():
    from candle_archive import Archive
    tape=Tape()
    archive=Archive()
    x=pd.read_parquet(OUT/"after_exit.parquet",filters=[("key","in",KEYS)])
    x=x.sort_values(["s","signal","key"],kind="stable").reset_index(drop=True)
    lo=tape.periods["full"][0];syms=tape.symbols.fillna({"name":""})
    x["symbol"]=syms.symbol.to_numpy()[x.s]
    x["name"]=syms.name.to_numpy()[x.s]
    for field in ["signal","entry","mark"]:
        x[field+"_date"]=tape.days[x[field]]
    x["exit"]=x.reason.map(LABELS)
    x["status_name"]=x.status.map(STATUSES)
    picks=x[x.key.isin(["L20","recover0_60","L30","r30_50","S60","sprofit20","net20_40","net15_60"])]
    for side,name in [(1,"多单明细"),(-1,"空单明细")]:
        clean(picks[picks.side==side],dict(symbol="股票",name="名称",key="编号",method="方案",signal_date="提示日",
           entry_date="开仓日",mark_date="退出或计价日",status_name="状态",exit="原因",extend="延长",
           days="持有天数",net="净收益",mae="过程最低净收益",dd="单笔最大回撤",
           wait="受阻日",stale="末价滞后日",jump="异常跳价"),name)
    post=x.assign(exit_label=x.reason.map(LABELS))
    post=post[post.status=="closed"]
    clean(post,dict(symbol="股票",name="名称",key="编号",method="规则",signal_date="提示日",
        entry_date="入场日",mark_date="模拟退出日",exit_label="原因",net="交易净收益",
        f5="退出后5日涨跌",state5="5日状态",f10="退出后10日涨跌",state10="10日状态",
        f20="退出后20日涨跌",state20="20日状态",gaps20="20日内缺报数",jump20="异常跳价标记"),"退出后股价逐笔")
    totals=read("post_exit")
    why=read("post_reason")
    why["why"]=why.source.map({**LABELS,"extended_time":"延后到期","guard":"收盘回本"})
    clean(why,dict(key="编号",method="规则",why="退出原因",h="退出后交易日数",closed="已平仓笔数",
        n="可计价笔数",pnl="每笔净收益",mean="退出后平均涨跌",median="退出后中位涨跌",
        down="下跌占比",up="上涨占比",by_date="退出日等权涨跌"),"按原因评估退出")
    clean(totals[totals.scope=="all"],dict(key="编号",method="规则",h="退出后交易日数",closed="已平仓",
        trades="可评估",exits="退出日期数",not_mature="未到期",missing="终点无报价",isolated="复权隔离",
        price="退出后平均涨跌",median="退出后涨跌中位数",up="后续上涨占比",down="后续下跌占比",
        flat="持平占比",by_date="退出日等权涨跌",by_name="股票等权涨跌"),"退出后股价汇总")
    x["key"]=x.key.map({k:i for i,k in enumerate(KEYS)})
    x["extend"]=x.extend.astype(int)

    fields="key side entry mark status_name exit extend style days net mae dd wait stale jump f5 f10 f20 state5 state10 state20 jump20".split()
    chart={}
    for sid,g in x.groupby("s"):
        code=syms.symbol.iat[sid]
        name=syms.name.iat[sid]
        span=tape.bars[sid]
        # The close series preserves the reviewed scale. The extra raw candles
        # are keyed by the exact same market sessions (including suspensions).
        marks,candles=archive.fetch(sid,g,len(span))
        c=span["cl"][marks]
        ok=(span["flag"][marks]&VALID)>0
        payload=dict(rows=json.loads(g[fields].to_json(orient="values",force_ascii=False,double_precision=10)),
              op=span["op"][g.entry].tolist(),indices=marks.tolist(),
              candles=base64.b64encode(candles.tobytes()).decode("ascii"),
              prices=base64.b64encode(np.where(ok,c,0.).astype("<f4").tobytes()).decode("ascii"))
        block=gzip.compress(json.dumps(payload,ensure_ascii=False,separators=(",",":"),allow_nan=False).encode(),mtime=0)
        chart[code[:6]]=[code,name,bool(syms.metadata.iat[sid]),base64.b64encode(block).decode("ascii")]
    render("review",dict(keys=KEYS,labels=TITLES,fields=fields,series=chart,dates=tape.days.tolist(),
           post=records(totals[totals.scope=="all"]),reasonStats=records(why)))


if __name__=="__main__":
    if "--review" not in sys.argv:overview()
    if "--summary" not in sys.argv:trades()
