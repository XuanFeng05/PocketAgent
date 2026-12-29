"""Generate a data-local research note and offline stock review page."""
from viewer_data import *
from html import escape


def table(cols,rows):
    head="".join("<th>"+escape(str(k))+"</th>" for k in cols)
    cells="".join("<tr>"+"".join("<td>"+escape(str(k))+"</td>" for k in row)+"</tr>" for row in rows)
    return '<div class="scroller"><table><thead><tr>'+head+"</tr></thead><tbody>"+cells+"</tbody></table></div>"


def pc(x):return f"{x:.2%}"
def pp(x):return f"{100*x:+.2f}"


def section(title,body,hero=False):
    tag="h1" if hero else "h2"
    return '<article class="card'+(" lead" if hero else "")+'"><'+tag+'>'+title+'</'+tag+'>'+body+'</article>'


def facts():
    a=read("risk_summary").query('group=="initial"').set_index("rule")
    b=read("continuous_summary").query('group=="initial"').set_index("rule")
    u=read("recovery_control").set_index(["period","ref"])
    z=read("recovery_cash").set_index("group").loc["all"]
    f=read("recovery_entry").query("group=='all' and h==20").iloc[0]
    y=read("recovery_control_years")
    one=a.loc["middle"]
    missing=read("continuous_quarantine")
    bad_count=int(missing.first_cohort.sum())
    stale_count=int(one.n-read("risk_summary").query('group=="quoted" and rule=="middle"').iloc[0].n)
    event_info=obj("reconcile")
    initial=event_info["initial"]
    pending=event_info["pending"]-event_info["initial_and_open"]
    main=f"""<p>先检验已经持有一只股票时，何时值得暂避。首批 {int(one.n):,} 只股票从 2019 年 1 月 3 日连续回放到 2026 年 11 月 27 日。每只股票独立计算，{one.beat:.2%} 的年化超过自身持有，{one.together:.2%} 同时提高年化并降低最大回撤。但单股回撤中位数仍达 {abs(one.draw):.2%}。</p>"""
    page=section("风险提示有用，空仓买点仍需单独研究",main,True)
    mapping={"hold":"一直持有","C_buy":"只买高分 20 日","C_avoid":"低分暂避 20 日","middle":"恢复到上半区再买回",
             "b80":"市场普遍跌破均线时买入","panic":"旧双重恐慌时买入"}
    rows=[]
    for name,title in mapping.items():
        if name=="middle":
            rows.append([title,pc(one["median"]),pc(one.draw),pc(one.invest),pc(one.beat),int(one.joint)])
        else:
            v=b.loc[name]
            rows.append([title,pc(v.cagr_med),pc(v.draw_med),pc(v.invest),pc(v.beat) if name!="hold" else "—",int(round(v.joint*v.n))])
    page+=section("给定一只股票，连续运行近八年",
       table(["只持该股或现金","年化中位数","最大回撤中位数","平均持股时间","跑赢持有","同时达标数"],rows)+
       f"""<p>同时达标指年化至少 20% 且最大收盘回撤不超过 15%。首批 {int(one.n):,} 只股票中，恢复后买回规则有 {one.up20:.2%} 达到年化目标，同时达标的有 {int(one.joint)} 只。持股时间按在开盘处理后持有的市场日占比计算。</p>
       <p>首日合格的 {int(one.n)+bad_count:,} 只中有 {bad_count} 只后来遇到复权隔离，不列入连续比较。另有 {stale_count} 只末日无有效报价，按最后报价估值。市场普遍跌破均线指至少 80% 有效股票收在 EMA26 下方。两种市场规则均从次开买入，持有 20 日，不要求个股评分。</p>""")
    rows=[]
    for ref,label in [("hold","一直持有"),("blind","固定日程暂避"),("other","跟随相似股暂避")]:
        t=u.loc[("later",ref)]
        rows.append([label,pc(t.control),pc(t.other_exposure),pc(t.ret),pp(t.edge),f"{int(t.years_better)} / {int(t.years)}"])
    v=u.loc[("earlier","other")]
    page+=section("相同股票换一套交易日期",
      f"""<p>每年重新确定年初股票，各股独立投入一份资金，先股间等权、再各年度等权。2019 至 2026 年共有 {int(t.n):,} 个股票年度，2026 年截至 11 月 27 日。这里按年重置资金，数值不能当连续复合年化。</p>"""+
      table(["对照方式","对照收益","对照持股时间","本股信号收益","差值 / 百分点","本股胜出年段"],rows)+
      f"""<p>本股信号平均持股 {t.exposure:.2%}。事先排好每 80 日暂避 20 日，或在年初按板块、成交额、波动和历史评分排好相邻股票，用它们自己的评分来决定这只股票的交易日期，每只股票各取 8 个对照。2014—2018 较早历史中，本股与相似股信号的收益分别为 {v.ret:.2%} 和 {v.control:.2%}，相差 {pp(v.edge)} 个百分点。</p>""")
    rows=[]
    for yr,r in y.groupby("year"):
        a0=r.set_index("ref")
        rows.append([str(yr)+(" *" if yr==2026 else ""),f"{int(r.n.iloc[0]):,}",pc(r.ret.iloc[0]),pc(a0.loc["hold","ret_ref"]),
          pc(a0.loc["other","ret_ref"]),pc(a0.loc["blind","ret_ref"]),pc(r.dd.iloc[0])])
    page+=section("按年份还原结果",table(["入场年","股票数","恢复后买回","一直持有","相似股时钟","固定日程","平均最大回撤"],rows)+
          "<p>* 2026 年为未满年度。多数股票会在同一天受到市场涨跌影响，不能将所有单股记录视为独立实验。</p>")
    page+=section("卖出有效，不代表买回时有新的超额收益",
        f"""<p>连续账户中 {int(z.n):,} 次实际卖出并完成买回，按每次等权，{z.win:.2%} 扣费后能多买回股票。空仓中位时长为 {z.median_wait:.0f} 个交易日，{z.over60:.2%} 超过 60 日。做对时平均节省 {z.positive:.2%}，做错时平均损失 {abs(z.negative):.2%}，均相对当次卖出金额。另有 {pending:,} 次卖出尚未买回，{initial} 条为首次暂缓建仓。</p>
        <p>买回当日起再看 20 个交易日，按日期等权的净收益 {f.net:.2%}，胜率 {f.win:.2%}，股价变化比同期可比市场平均差 {pp(f["diff"])} 个百分点，单项区间 [{pp(f.lo)}, {pp(f.hi)}]。这项统计含首次暂缓后买入的窗口。恢复后买回的用途是结束避险。</p>""")
    rows=[]
    for name,label in [("middle","后 10% 暂避，超过中位数恢复"),("alert05","后 5% 暂避"),("alert15","后 15% 暂避"),
        ("return40","超过第 40 百分位恢复"),("return60","超过第 60 百分位恢复"),("restore60","满 60 日尝试买回"),
        ("fee3","每边成本 0.3%"),("lag_one","两侧指令各延迟一日"),("EMA","只看 EMA26 乖离反向排名"),("D","固定首次训练权重"),
        ("cash","空仓开始，首次超过中位再入场"),("after_risk","等待首次风险和恢复后入场")]:
        v=a.loc[name]
        rows.append([label,pc(v["median"]),pc(v.draw),pc(v.invest),pc(v.beat)])
    page+=section("改变门槛、开始方式和费用",table(["对照规则","年化中位数","回撤中位数","平均持股时间","跑赢持有"],rows)+
                 "<p>这些是看过历史结果后增加的比较。相同阈值在不同股票上的效果有明显差异。</p>")
    g=read("price_long").query("group=='initial'").set_index("rule")
    v=read("price_windows").set_index("atr")
    rows=[]
    for n in (1,2):
        item=g.loc["atr"+str(n)];trade=v.loc[n]
        rows.append([str(n)+" ATR14",f"{int(trade.early):,}",f"{int(trade.saved):,}",f"{int(trade.cost):,}",
                  pc(item.annual),pc(item.dd)])
    page+=section("卖出后股价上涨，要不要追着买回",
       "<p>用卖出前已知的 ATR14，收盘超过卖价加给定距离则次开尝试买回。先在原有空仓窗口里核算买贵和买便宜的次数，再完整回放全部进出。</p>"+
       table(["提前恢复门槛","提前次数","买得更便宜","买得更贵","连续年化中位数","最大回撤中位数"],rows)+
       "<p>提前买回减少了错过大涨的次数，却也更容易在价格回落前重新持股。两种门槛都没有提高单股年化中位数。</p>")
    v=read("recovery_groups").query("period=='later'").set_index("group")
    rows=[]
    for key,title in [("board_main","主板"),("board_gem","创业板"),("board_star","科创板"),
         ("start_atr1","年初低波动组"),("start_atr2","年初中波动组"),("start_atr3","年初高波动组"),
         ("start_liquid1","年初低成交额组"),("start_liquid2","年初中成交额组"),("start_liquid3","年初高成交额组")]:
        r=v.loc[key]
        rows.append([title,int(r.n),pc(r.actual),pc(r.hold),pc(r.peer),pp(r.edge),f"{int(r.up)} / {int(r.years)}"])
    page+=section("本股信号在哪些组更有用",table(["年初分组","股票年度数","本股信号","持有","相似股信号","比相似股 / 百分点","领先年段"],rows)+
       "<p>按当时板块或年初个股 ATR 比例、成交额分组。同一股票可在不同年份属于不同组。</p>")
    page+=section("查看明细",'<p><a href="个股连续回测.csv">所有股票的连续回测表</a>　<a href="focus_windows.csv">两只示例股票的逐笔记录</a>　<a href="结论.md">研究结论</a></p>')
    return page


def notes():
    d=read("family24").query("model=='C'")
    r=read("signals_summary").query("model=='C' and period=='test' and h==20").set_index("side")
    buy=r.loc[1];sell=r.loc[-1]
    page=section("这是一套用于已有持仓的候选规则",
        "<p>页面使用本机沪深前复权档案。数据截止 2026 年 11 月 27 日。没有实时行情、下单、做空或借券。本页不改变 PocketAgent 原策略。</p>",True)
    page+=section("怎样读单股图",
        """<ol><li>每只股票从第一个有合格评分且下一开盘可买的日期开始。默认持股，如果第一晚已触发风险提示，先留现金。每次只持该股票或现金，全额切换。</li>
        <li>收盘后全市场排名进入后 10%，下一开盘尝试卖出。提示按同股 20 个市场日内首条计，空仓期间同样计时。卖出受限时遇到可用开盘继续卖，至第 19 个开盘，过期后等待下一次。尚未卖出时不重复建仓。</li>
        <li>卖出后等当晚分位严格高于 50，次开尝试买回。受限时等下次仍达标的可买开盘。缺少评分时不能发出新的评分指令。参考版固定在信号后第 20 日收盘买回，受限则顺延。</li>
        <li>蓝点标明信号评分，蓝色标签放在实际卖出或首次暂缓的开盘。橙点是买回前一晚的评分，橙色标签是买回开盘。淡色背景表示空仓区间。涨用红色、跌用绿色。</li>
        <li>股数变化按卖出后所得现金可买回的股数与原来股数之比减一。计入两侧成本，首次暂缓入场单独显示。终点持仓估值已扣预计卖出费用。图中前复权报价主要用于计算比例，不等于当日原始盘口价格。</li></ol>""")
    page+=section("评分来自哪些信息",
        """<p>每天只在合格股票中横向排名。原价至少 2 元，20 日成交额代理至少 3,000 万元，近 126 个交易日至少 100 个报价，近期成交连续，回看窗口避开无法核对的复权变动。技术分位 80 表示当天排名约高于 80% 的合格对象，不代表有 80% 的上涨概率。</p>
        <p>联合模型用 41 个量价、趋势、波动和相对强弱特征，对每日排名的一次项与平方项做固定正则的岭回归。标签为次开到第 20 日收盘的股价变化，截取在 ±30% 内，再减去同日平均。日内股票等权，各日等权。2011 年开始积累，每年只使用当时已走完 20 日的样本估计。</p>
        <p>“只买前 10%”仅在当日排名进入前 10% 时按上述间隔发出买入提示。次开尝试买入，持有 20 日到期收盘退出，卖出受限则顺延。它与低分卖出和恢复后买回相互独立。</p>
        <p>完整变量名称、历年权重和最后训练日期见 <a href="feature_list.csv">指标表</a>、<a href="coefficients.csv">权重表</a>、<a href="windows.csv">训练窗口</a>。</p>""")
    labels={"market":"同日市场","peer":"同日相似股","priority":"原池最多选 5 只"}
    rows=[["买入" if x.side==1 else "卖出",labels[x.item],int(x.n),pp(x.diff),f"[{pp(x.lo)}, {pp(x.hi)}]",f"{x.holm:.4g}"] for x in d.itertuples()]
    page+=section("预先约定的检验与追加探索",
       f"""<p>不依赖旧策略的每日独立提示，按同日股票等权再各日等权。前 10% 的股票次开到第 20 日收盘平均上涨 {buy.change:.2%}，扣费胜率 {buy.win:.2%}。后 10% 的股票平均变动 {sell.change:.2%}，有 {sell.directional_win:.2%} 下跌。相似股从同日同板块且未进入该方向极端组的对象中，按此前波动、成交额、EMA26 偏离、5 日和 20 日涨跌取最近 15 只。</p>"""+
       table(["方向","对照","日期数","方向差 / 百分点","单项 95% 区间","校正 p"],rows)+
       """<p>卖出方向以少涨或多跌为正，原池卖侧只作方向模拟。原池比较列出确实需要筛选的日期数。24 项检验统一做 Holm 校正，区间按市场日计算 Newey–West 标准误。恢复后再买回、市场窗口组合、时长与费用对照均为追加探索，不享有这组校正。历史被反复研究，真实效果要用后续新数据核验。</p>
       <p><a href="family24.csv">24 项主检验</a>　<a href="risk_summary.csv">连续回放压力测试</a>　<a href="recovery_control_years.csv">各年度对照</a>　<a href="recovery_cash.csv">已完成往返</a></p>""")
    page+=section("哪些结果不能直接外推",
      f"""<p>沪深本地历史可能缺少退市股票和部分历史报价。缺失报价沿用最后有效收盘估值。对无法核实的复权片段作隔离，连续组有 {len(read("continuous_quarantine"))} 只因此未纳入。价格边界是历史代理，无法完整还原 ST 身份、盘中流动性、集合竞价排队、整手及冲击成本。没有现金利息。股票数量不能替代独立行情段数。</p>
      <p>每张图只展示一个历史案例。讯飞和禾盛两个快捷案例分别选择了明显受益和明显失误的区间，不能代表期望收益。年化从实际首个开盘到样本截止按日历日复合，不满一年不显示。回撤从逐日收盘净值历史高点计算。</p>""")
    return page


def write_page():
    text=lambda key:(HERE/key).read_text(encoding="utf8")
    info=obj("catalog");inline=obj("inline")
    raw=text("desk.html")
    for k,t in {"CSS":text("desk.css")+"\n"+text("practice.css"),"END":info["dates"][-1],"JS":"\n".join(text(x) for x in ("desk.js","desk_charts.js","practice.js")),
             "FINDINGS":facts(),"NOTES":notes(),"INFO":json_safe(info),"IN":json_safe(inline)}.items():
        raw=raw.replace("@@"+k+"@@",t)
    assert "@@" not in raw
    (OUT/"index.html").write_text(raw,encoding="utf8")
    print("offline page",len(raw),info["count"])


if __name__=="__main__":write_page()
