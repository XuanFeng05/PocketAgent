"""Build a local evidence page and note from emission files. No remote assets."""
from guard_data import *
from policies import NAMES
from html import escape

def table(fields,rows):
    header="".join(f"<th>{escape(x)}</th>" for x in fields)
    body="".join("<tr>"+"".join(f"<td>{escape(str(x))}</td>" for x in line)+"</tr>" for line in rows)
    return '<div class="scroll"><table><thead><tr>'+header+"</tr></thead><tbody>"+body+"</tbody></table></div>"


def section(title,parts,hero=False):
    tag="h1" if hero else "h2"
    return '<article class="card'+(' lead' if hero else '')+'"><'+tag+'>'+title+'</'+tag+'>'+parts+'</article>'


def pc(x):return f"{x:.2%}" if np.isfinite(x) else "—"
def pp(x):return f"{100*x:+.2f}" if np.isfinite(x) else "—"
def count(x):return f"{int(x):,}"


def minute_notes():
    if not (OUT/"minutes/measure.csv").exists():return []
    rows=read("minutes/measure")
    if rows.empty:return []
    tape=read("minutes/observations")
    selected=tape[tape.case]
    n=int(read("full/auction").query("name=='high_vol'").all_count.iloc[0])
    inputs=pd.read_parquet(OUT/"full_features.parquet",columns=["vol","clv"])
    ledger=pd.read_parquet(OUT/"full_base.parquet",columns=["s","sold","initial"])
    mask=(inputs.vol>=3)&(inputs.clv<.5)&~ledger.initial
    live=ledger.loc[mask,["s","sold"]].rename(columns={"sold":"day"})
    old=selected.set_index("i")[["s","day"]].sort_index()
    if n!=len(selected) or not old.index.equals(live.index) or not np.array_equal(old.values,live.values):
        raise RuntimeError("Minute samples differ from current alerts. Run --from-stage minutes")
    e=rows[rows["sample"]=="eligible"].set_index("clock")
    v=e.loc["m1500"]
    good=selected[selected.state=="complete"]
    assert len(good)==v.n
    recent=int((good.year>=2025).sum())
    texts=[
        f"单看放量收弱的 {count(n)} 次原卖出，只有 {count(v.n)} 次（{pc(v.n/n)}，分布在 {count(v.days)} 个交易日）能核对全部 48 根五分钟线、日线开高低收、复权比例和成交量。其中 {count(recent)} 次集中在 2025 和 2026 年。",
        f"从原卖出开盘算到 10:00、11:30、14:55、收盘，逐笔平均涨跌分别为 {pc(e.loc['m1000','avg'])}、{pc(e.loc['m1130','avg'])}、{pc(e.loc['m1455','avg'])}、{pc(v.avg)}。最后五分钟的中位数为 {pc(e.loc['last5','median'])}。有 {int(v.n-v.free)} 次收盘在原模型中受卖出限制。这里只复核价格路径，无法验证实际成交。"]
    pair=rows[rows.clock=="m1500"].set_index("sample")
    if {"paired","controls"}.issubset(pair.index):
        a,b=pair.loc["paired"],pair.loc["controls"]
        texts.append(f"按相同告警日、相同交易板块预先匹配，要求卖出同日且双方分钟记录齐全，剩 {count(a.n)} 对。放量收弱组日内平均 {pc(a.avg)}，其他原卖出样本 {pc(b.avg)}。该子样本不能证明放量收弱股有独特的反弹优势。")
    return texts


def discount_notes():
    x=read("discount/summary").query("period=='full' and rule=='turn10'").set_index("group")
    a=x.loc["break"];z=x.loc["rapid"]
    counts=read("where_helped").query("rule=='base'").set_index("group")
    assert a.n==counts.loc["break60","n"] and z.n==counts.loc["hot_break","n"]
    p=read("discount/accounts").query("period=='full' and group=='initial'").set_index("rule")
    u=p.loc["turn10"];v=p.loc["active"]
    return [
        "保留原来的突破卖单。只在收盘回落至原卖价九折或以下，且收盘高于昨收与五日均线、评分分位在 10 以上且不高于 50 时，尝试次开买回。模拟上限为原卖价九折与当晚收盘上方 1% 中较低的一个。开盘未低于上限或无法交易时，等收盘重新判断。正常恢复优先。",
        f"在 {count(a.n)} 次已完成的突破卖出中提前买回 {count(a.chosen)} 次。买回贵了两成的次数从 {count(a.up20_before)} 降至 {count(a.up20)}，急涨贴高组从 {count(z.up20_before)} 降至 {count(z.up20)}。但提前买回中有 {pc(a.worse_rate)} 比等待原买回更贵，{pc(a.risk_after)} 在原恢复之前或当时又从提前买价跌了至少一成。",
        f"九折限价在同一窗口内天然保住躲过一成下跌的次数。若看原本避开至少两成下跌的 {count(a.down20_before)} 次，有 {count(a.down20_lost)} 次不再达到这一档，另有 {count(a.down20-a.down20_before+a.down20_lost)} 次新增。仅看提前买回的部分，原有利操作的对数收益只保留了 {pc(a.picked_protection)}。",
        f"沿用原告警时间，单股年化中位数从 {pc(u.base_ann)} 变成 {pc(u.annual)}，最大回撤幅度中位数从 {pc(-u.base_dd)} 变成 {pc(-u.dd)}。若提前买回后立即按原间隔受理新卖出，两项是 {pc(v.annual)} 和 {pc(-v.dd)}。两种时钟均按日独立重放。"
    ]


def result_page():
    full=read("full/review").set_index("rule");u=full.loc["twin"];c=full.loc["close_vol"];old=full.loc["base"]
    z=read("where_helped");br=z.query("rule=='twin' and group=='break60'").iloc[0]
    x=read("full/groups").set_index("group")
    y=read("yearly_summary").query("period=='all'").set_index("rule")
    rows=[];pages=[]
    pages.append(section("多数卖点仍应照旧。能改进的是少数成交时点",
        f"""<p>候选把首批单股年化中位数从 {pc(old.annual)} 提到 {pc(u.annual)}，全样本的卖飞损失减少 {pc(u.pain_reduction)}。但在真正突破 60 日前高的 {count(br.n)} 笔已完成交易中，卖后至买回上涨至少两成的次数只从 {count(br.up20_before)} 降到 {count(br.up20)}。没有证据支持将突破普遍视为继续持有的理由。</p>""",True))
    for key,name in [("base","原版低分卖出"),("close_vol","放量收弱改收盘"),("weak10","普跌弱股等十天"),
       ("twin","主候选 · 两项调整"),("severe","极端普跌提前恢复"),("triple","主候选加极端回补"),
       ("always5","无条件晚卖五天"),("skip60","新高免卖"),("skipfast","急涨收最高免卖")]:
        r=full.loc[key]
        rows.append([name,pc(r.annual),pc(r.dd),pc(r.beat) if key!="base" else "—",pc(r.lose) if key!="base" else "—",
             count(r.up20),pc(r.pain_reduction),pc(r.protection),pc(r.keep10)])
    pages.append(section("一只股票一直跟踪，哪个方案更好",
       f"""<p>从 2019 年 1 月 3 日至 2026 年 11 月 27 日，不做年度重置。左侧年化、回撤和跑赢跑输比例按共同起点的 {count(old.n_x)} 只股票统计。右侧卖飞、保护指标按全部 {count(old.n_y)} 笔非首次且已完成往返计算。</p>"""+
       table(["规则","年化中位","回撤中位","跑赢原版","跑输原版","卖飞 ≥20%","损失降低","保护保留","躲跌保留"],rows)+
       f"""<p>“保护保留”逐笔计算原来的有利卖出保留了多少收益，上限是原收益。“躲跌保留”指原先避开下跌至少 10% 的窗口，仍避开相同幅度的比例。主候选逐股年化差的均值为 {pp(u.annual_gap)} 个百分点，中位数为 {pp(u.paired)} 个百分点。{pc(u.both_better)} 既提高年化又减小回撤，{pc(u.both_worse)} 两者都变差。</p>"""))
    path=read("excursions").query("part=='all'").set_index("rule")
    pages.append(section("少卖飞，付出了多少代价",
       f"""<p>主候选覆盖 {count(u.chosen)} 笔已完成的交易。原本的 {count(u.up20_before)} 次大幅卖飞有 {count(u.up20_saved)} 次不再达到阈值，另新增 {count(u.up20_new)} 次，净少 {count(u.up20_before-u.up20)} 次。</p>
       <p>原本避开下跌至少一成的 {count(u.down10_before)} 次有 {count(u.down10_lost)} 次失去这层保护，又新增 {count(u.down10-u.down10_before+u.down10_lost)} 次。只在触发调整的子组里，原有利操作收益保留 {pc(u.subset_protect)}，躲跌保留 {pc(u.subset_keep10)}。大多数交易没动，整体保留率会明显高于这一组。</p>
       <p>若看空仓期间任一有效收盘或实际买回价曾比原卖价高 20% 的情况，原版有 {count(path.loc['base','peak20'])} 次，主候选有 {count(path.loc['twin','peak20'])} 次。这与买回时实际少拿多少股是两个问题。</p>"""))
    rows=[]
    for key,title in [("all","所有实际卖出"),("new60","收盘突破前 60 日最高"),("new60run","其中五日涨超 10% 且贴高收盘"),
             ("quiet_break","缩量创新 20 日收盘高、无涨停"),("volClose","三倍量且收在下半区")]:
        v=x.loc[key]
        rows.append([title,count(v.alerts),pc(v.f20),pc(v.f60),count(v.priced_60),pc(v.up60),pc(v.down60),pc(v.up20),pc(v.down10)])
    pages.append(section("如何区分升势和过热",table(["告警日特征","实卖笔数","20 日股价","60 日股价","路径样本","先涨 20%","先跌 10%","空仓涨 ≥20%","空仓跌 ≥10%"],rows)+
       """<p>从原卖出开盘起按收盘价检验。先涨 20% 与先跌 10% 的门槛不对称，部分股票两条线都没碰到。不能把这两列直接作为赔率。各组可能重叠。缩量新高的样本很小，后段效果回落。</p>"""))
    a=read("late/confirmation").query("sample=='cash' and wait==5 and group=='strong'").iloc[0]
    pages.append(section("等五天确认，还能追上吗",
       f"""<p>2024 年起，突破后五日收盘始终不低于前高减半个 ATR，第五日高于告警日最高价，期间还跑赢市场，而且账户仍在现金、次开可以买。符合条件的 {count(a.n)} 次从原卖出到确认后的开盘已涨 {pc(a.prior)}。在此之后，未来 20 日平均 {pc(a.f20)}，60 日平均 {pc(a.f60)}。把前面的涨幅也算成能捕捉的收益，会夸大确认信号的效果。</p>"""))
    rows=[]
    for key,label in [("early","2014—2018"),("dev","2019—2023"),("late","2024—2026.11"),("full","2019—2026.11")]:
        d=read(key+"/review").set_index('rule')
        r=d.loc["twin"]
        rows.append([label,count(r.n_x),pc(r.base_ann),pc(r.annual),pp(r.annual_gap),pc(r.base_dd),pc(r.dd),pc(r.pain_reduction),pc(r.keep10)])
    pages.append(section("不同市场时期重新开账",table(["时期","期初账户","原年化","候选年化","配对均值差 / 点","原回撤","候选回撤","损失降低","躲跌保留"],rows)+
          """<p>年化与回撤列都是各自的个股中位数。较早时期候选的年化中位数上升，但同股年化差的平均值为负。全程与分段有重叠，不能把它们当作四次独立验证。</p>"""))
    annual=read("yearly")
    prices=annual.pivot(index="year",columns="rule",values="ret")
    rows=[[yr,pc(v.base),pp(v.close_vol-v.base),pp(v.weak10-v.base),pp(v.twin-v.base),pp(v.severe-v.base),pp(v.skip60-v.base)] for yr,v in prices.iterrows()]
    pages.append(section("每年年初重新开始的独立账户",
       f"""<p>合计 {count(y.loc["twin","n"])} 个股票年度。原版为逐股平均收益，其他列为相对原版的收益差，单位是百分点。2026 年只统计到 11 月 27 日。</p>"""+
       table(["年份","原版收益","放量改收盘","普跌暂缓","主候选","极端回补","新高免卖"],rows)+
       f"""<p>放量收弱改收盘在 {int(y.loc['close_vol','wins'])}/13 个年段的均值高于原版，但年段平均只增加 {pp(y.loc['close_vol','diff'])} 个百分点。每年的数字基于当时可用的股票，不能把这些差额累计成单股年化。</p>"""))
    fam=read("late/family").set_index("rule");rows=[]
    for key,v in fam.iterrows():
        rows.append([NAMES[key],count(v.n),count(v.n_days),pc(v.effect),pc(v.lo)+" 至 "+pc(v.hi),f"{v.p_holm:.3f}"])
    v=read("matched_quotas").query("period=='late' and rule=='twin' and matching=='style'").iloc[0]
    pages.append(section("与同日随机操作比较",
       f"""<p>较晚期按原告警日、板块、近五日涨幅和 ATR 比例分组，随机抽取相同数量的股票执行对应改动。原候选每次入选的对数持股增量是 {pc(v.observed)}，同组随机期望 {pc(v.control)}，两者差 {pp(v.effect)} 个百分点。这个比较检验能否挑出更合适的股票。</p>
       <p>下表另以完全不改的原版为零，计算 2024 年起每次入选信号的平均对数持股增量，含期末估值。区间为单项 95% 近似区间，p 值对六个候选统一作 Holm 校正。</p>"""+
       table(["方案","触发笔数","触发日","每次均值","单项区间","校正 p"],rows)+
       """<p>主候选整体证据不足。极端普跌条件只有少量交易日，特别容易受一两轮行情影响。其他事后追加方案没有计入该检验组。</p>"""))
    bal=read("balanced_barriers").query("period=='full'").set_index("group")
    match=read("balanced_pairs").query("period=='late' and matching=='risk'").set_index("metric")
    rows=[[label,count(v.n),pc(v.up),pc(v.down),pc(v.neither),pc(v.mean_change)] for label,v in
           [("5 日涨超 10% 且贴高收盘",bal.loc["fast"]),("其他 60 日突破",bal.loc["other"])]]
    pages.append(section("把涨跌门槛都设为一成",
       """<p>只比较原规则确实卖出的 60 日突破。用卖出开盘作基准，观察前 20 个交易日哪个方向先触线。至少要求 16 个有效收盘，两条线均未到的记录保留。</p>"""+
       table(["类型","有效窗口","先涨 10%","先跌 10%","都未到","第 20 日平均涨跌"],rows)+
       f"""<p>2024 年起，按同一日期、同板块、相近 ATR 比例等量比较，两组各 {count(match.loc["fail20","n"])} 次。先涨比例差为 {pp(match.loc["run20","diff"])} 个百分点，先跌比例差为 {pp(match.loc["fail20","diff"])} 个百分点。这里按日期等权，和上表逐笔统计的样本及权重不同。</p>"""))
    discr=read("discrimination").query("period=='late' and predictor=='up_minus_down'").set_index("group")
    pair=discr.loc["breakout"];fast=discr.loc["rapid"]
    x=read("open_vs_close").query("period=='full'").set_index("group")
    pages.append(section("模型能在同日辨认哪只股票会走强吗",
         f"""<p>2024 年起，在 {int(pair.days)} 个可比较日期，把当天后来先涨两成的突破股与先跌一成的突破股两两比较。用此前训练的延续与回落分数之差排序，逐日等权，排对比例 {pc(pair.matched)}，单项 95% 区间 [{pc(pair.lo)}, {pc(pair.hi)}]。急涨贴高组为 {pc(fast.matched)}，区间 [{pc(fast.lo)}, {pc(fast.hi)}]。随机排序的参照是 50%，这组结果对触线边界敏感，且未作多重比较校正。</p>
         <p>原卖出开盘前已经产生的隔夜涨跌也很关键。急涨贴高突破组从告警收盘到次开平均 {pc(x.loc["fast","gap"])}，其后日内 {pc(x.loc["fast","intraday"])}。三倍量但收弱组隔夜 {pc(x.loc["volclose","gap"])}，其后日内 {pc(x.loc["volclose","intraday"])}。仅比较能按计划在次开卖出的样本。</p>"""))
    pages.append(section("跌过一成，重新走强就提前买回？",
             "".join("<p>"+escape(t)+"</p>" for t in discount_notes())+
             '<p><a href="discount/summary.csv">窗口得失</a>　<a href="discount/accounts.csv">分期账户</a>　<a href="discount/full_fills.csv">九折回补明细</a></p>'))
    extra=minute_notes()
    if extra:
        pages.append(section("原卖出日的五分钟线复核",
                     "".join("<p>"+escape(t)+"</p>" for t in extra)+
                     '<p><a href="minutes/measure.csv">时点统计</a>　<a href="minutes/coverage.csv">覆盖与缺失</a></p>'))
    return "".join(pages)

def rules_page():
    return "".join([
      section("历史研究 · 只评估已有持仓",
           """<p>旧技术评分每天收盘后在合格沪深股票中横向排名。分位越低，当晚预测的相对表现越弱。“第 10 百分位”代表在靠后的一成，不能当作下跌概率。所有案例都是历史模拟。</p>""",True),
      section("交易规则",
       """<ol><li>原版在分位不高于 10 时告警。次开起尝试卖出，最多等至第 19 个交易日开盘。每只股票 20 个市场日内只认第一条告警，空仓期间仍计时。首次遇低分先不建仓，单独标示。</li>
       <li>卖出后，评分恢复至严格高于第 50 百分位才在次开买回。买回受阻则之后逐日重验。候选保留一个原版虚拟时钟，提前买回或未卖后，等虚拟账户也恢复才响应下一次独立告警。</li>
       <li>主候选优先处理市场普跌。若当晚至少 80% 的有效股票收在各自 EMA26 下方，且本股也低于自己的 EMA26，则暂缓十个交易日，从第 11 个开盘尝试卖，若评分先恢复则撤销。原来的有效期不延长。</li>
       <li>否则，若告警日成交量至少为之前 20 根日线平均量的三倍，收盘严格低于最高最低的中点，则改到第一个开盘可卖日的收盘处理。若收盘受阻，后续开盘继续尝试。收盘失败后，若评分恢复，下一开盘前就撤单，绝不用开盘后的价格倒推决定。其他持仓仍按原规则。</li>
       <li>极端普跌回补是单独的压力对照。曾实际卖出且账户仍空仓，市场至少九成个股低于 EMA26，本股也低于 EMA26，当日分位超过 10，才在次开尝试买回。它在更早时期出现明显反向表现。</li></ol>"""),
      section("图表和结果怎样读",
       """<p>蓝色底显示原账户空仓期，蓝点和橙点分别为原卖价与候选成交价，绿点为原买回价。紫线标出此前 60 个市场日内盘中最高价。成交量倍数为本日成交股数除以此前 20 根日线的均量。K 线和比较价格均为同一快照的前复权值。股票名称使用本地名称表，历史名称可能有变更。</p>
       <p>日历均按上海交易日。告警发生在收盘后。卖出后第 N 个交易日的收益从原实际卖出开盘算起，包含卖出当天。先涨 20% 或先跌 10% 只看收盘，满 60 个市场日且至少 48 日有报价才统计。无报价日不产生虚构的触线。</p>
       <p>每边成本 0.1%，不计现金利息、整手与市场冲击。完成往返的持股倍数为卖出价除以买回价，再乘 0.999 / 1.001。用各笔负对数的绝对值汇总卖飞损失，正对数之和衡量避险。逐笔保留量取原有正收益与新正收益中的较小值。全程胜负与每年重置账户、事件观察分别统计。</p>
       <p>所有个股单独执行，不进行选股调仓。实际可比样本共 5,325 只，其中 1,728 只从 2019-01-03 同步开始。复权无法核对的样本统一剔除，可能仍缺退市股。期末未买回操作单列，净值按有效报价和现金计。日线只能近似成交限制，历史 ST、极端波动、停牌与收盘价格可得性会影响结果。</p>"""),
      section("资料和复核",
       """<p>此前用于形成模型的年份仍是历史资料。本次先固定原模型与时钟，用 2019—2023 开发，再单列 2024 年至 2026-11-27 和 2014—2018。各期按当时截止日重建。早期沪市收盘价仅作估值敏感性比较。三只同日股票是为展示分歧而挑选的日期，全样本统计才是比较基础。</p>
       <p>假设参考 <a href="https://onlinelibrary.wiley.com/doi/10.1111/j.1540-6261.2004.00695.x">52 周高点与动量研究</a>、<a href="https://arxiv.org/abs/1503.03548">中国市场触及涨跌停后的走势研究</a>。成交口径参考 <a href="https://edu.sse.com.cn/attention/c/4747950.shtml">上交所收盘机制说明</a>。阈值和策略由本项目设定。</p>
       <p><a href="结论.md">本机报告</a>　<a href="逐股对照.csv">逐股比较</a>　<a href="full/review.csv">全期账户</a>　<a href="late/family.csv">较晚期六个检验</a>　<a href="yearly.csv">逐年比较</a>　<a href="matched_quotas.csv">同样数量随机对照</a>　<a href="sensitivity.csv">成交压力</a>　<a href="all_breaks/summary.md">全部突破日</a>　<a href="daily_audit.csv">独立成交复核</a></p>""")
    ])


def publish():
    def src(name):return (HERE/name).read_text(encoding="utf8")
    def payload(name):return (OUT/name).read_text(encoding="utf8")
    html=src("lab.html")
    for token,value in {"CSS":src("lab.css"),"JS":src("charts.js")+"\n"+src("lab.js"),
        "RESULTS":result_page(),"METHODS":rules_page(),"DATA":payload("guard_catalog.json"),
        "DEMO":payload("guard_examples.json")}.items():
        html=html.replace("@@"+token+"@@",value)
    assert "@@" not in html
    (OUT/"index.html").write_text(html,encoding="utf8")
    print("page",len(html))


if __name__=="__main__":
    with study_command(OUT):publish()
