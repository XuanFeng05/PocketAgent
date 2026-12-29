"""Save local explanations and row-level evidence, without editing any production signal."""
from publish_guard import *


def report():
    a=read("full/review").set_index("rule")
    control=a.loc["base"];twin=a.loc["twin"];direct=a.loc["skip60"];moc=a.loc["close_vol"]
    grp=read("where_helped").query("rule=='twin'").set_index("group")
    h=grp.loc["break60"]
    g=read("full/groups").set_index("group")
    hot=g.loc["new60run"]
    symmetric=read("balanced_barriers").query("period=='full'").set_index("group")
    matched=read("balanced_pairs").query("period=='late' and matching=='risk'").set_index("metric")
    e=read("excursions").query("part=='all'").set_index("rule")
    win=read("window_counts").query("sample=='closed'").set_index("rule")
    l=read("late/review").set_index("rule");late=l.loc['twin']
    t=read("late/family").set_index("rule")
    v=read("matched_quotas").query("rule=='twin' and period=='late' and matching=='style'").iloc[0]
    f=read("open_vs_close").query("period=='full'").set_index("group")
    adc=read("full/auction").set_index("name").loc["high_vol"]
    gap=read("discrimination").query("period=='late' and predictor=='up_minus_down'").set_index("group")
    z=gap.loc["breakout"];fast=gap.loc["rapid"]
    steady=read('stale/accounts').query("period=='full' and group=='initial'").set_index("rule")
    allpairs=read('all_breaks/pairs').query("segment=='all' and match=='date_board' and comparison=='three' and vs=='above'")
    same=allpairs.query("route=='opportunity' and phase=='late'").set_index("horizon")
    confirm=read("late/confirmation").query("wait==5 and sample=='cash' and group=='strong'").iloc[0]
    years=read("yearly_summary").query("period=='all'").set_index("rule")
    yearly=read("yearly").query("rule=='twin'")
    stress=read("sensitivity").query("period=='late' and rule=='close_vol'").set_index("case")
    tail=read("tail_timing").query("group=='all'").set_index("criterion")
    walk=read('walk/summary').query("period=='full' and choice=='q95' and action=='skip' and regime=='expanding'").iloc[0]
    path=read("time_model/scores").query("period=='full' and model=='early' and q==20").iloc[0]
    examples=read("case_sales")
    case=examples.query("alarm=='2025-09-15'").set_index("symbol")
    cases=[]
    for sym in ["000572.SZ","002290.SZ","603239.SH"]:
        r=case.loc[sym]
        cases.append(f"| {r['name']} {sym[:6]} | {r.vol:.2f} | {pc(r.r5)} | {pc(r.f20)} | {pc(r.f60)} | {r.wait} | {pc(r.base_new_change)} |")
    sim=[]
    for key,title in [("base","原版低分暂避"),("close_vol","放量收弱改次收盘"),("weak10","普跌弱股等十日"),
        ("twin","主候选，两条合并"),("always1","无条件晚卖一个开盘"),("always5","无条件晚卖五个开盘"),
        ("skip60","突破 60 日前高就免卖"),("skipfast","急涨贴高就免卖"),("severe","极端普跌提早恢复"),("triple","主候选加极端普跌")]:
        r=a.loc[key]
        sim.append(f"| {title} | {pc(r.annual)} | {pc(r.dd)} | {count(r.up20)} | {pc(r.pain_reduction)} | {pc(r.protection)} | {pc(r.keep10)} |")
    times=[]
    for k,title in [("early","2014—2018 复核"),("dev","2019—2023 开发"),("late","2024—2026.11 复核"),("full","2019—2026.11 连续")]:
        r=read(k+'/review').query("rule=='twin'").iloc[0]
        times.append(f"| {title} | {count(r.n_x)} | {pc(r.base_ann)} | {pc(r.annual)} | {pp(r.annual_gap)} | {pc(r.base_dd)} | {pc(r.dd)} | {pc(r.pain_reduction)} |")
    pos=examples.query("symbol=='600570.SH' and alarm=='2025-06-13'").iloc[0]
    neg=examples.query("symbol=='002290.SZ' and alarm=='2022-08-01'").iloc[0]
    result=f"""# 突破还是过热 · 个股卖点复核

**结论是保留原版风险提示，测试成交时点的小幅改动。还不能可靠判断哪些股票即将进入主升浪。** 主候选全样本少了 {count(twin.up20_before-twin.up20)} 次上涨至少 20% 的卖飞，其中真正发生在 60 日突破组的净改善只有 {int(h.up20_before-h.up20)} 次。大部分价值来自在普遍下跌时少卖在低位。

[离线 K 线复盘](index.html) · [逐股年化和回撤](逐股对照.csv) · [六只案例的逐笔明细](case_sales.csv) · [分段收益与风险](full/review.csv)

## 1. 真正的问题在哪里

延续前一轮的设定，假定原来持有一只股票。原版收盘后技术评分进入当日合格股票后 10% 时，下一可卖开盘暂避，等评分高于中位数才在可买开盘恢复。只在这只股票和现金之间切换。没有股票能靠换仓转移亏损。

- 2019-01-03 至 2026-11-27 共 5,325 个可复核账户，发生 56,990 次模拟卖出。55,808 次在样本期内买回，1,182 次到期末仍未买回，另有 522 次首次暂缓建仓。原版的信号日、成交日及价格变化已逐笔复核。
- 在 {count(h.n)} 个已完成的突破卖出窗口中，有 {count(h.up20_before)} 次买回时已比卖价贵至少 20%，却有 {count(h.down10_before)} 次买回时比原卖价低至少 10%。若只因突破而继续持有，会把这些保护一并放弃。
- 在原版模拟卖出、收盘越过此前 60 个交易日的盘中最高、同时 5 日涨幅超 10% 且收在当天最高附近的股票中，能评估后续 60 日路径的有 {count(hot.priced_60)} 笔。先涨 20% 的有 {count(hot.up_first)} 笔（{pc(hot.up60)}），先跌 10% 的有 {count(hot.down_first)} 笔（{pc(hot.down60)}）。两条界线不对称，只用来表述路径。平均 20 日股价变化 {pc(hot.f20)}、60 日 {pc(hot.f60)}。
- 2024 年起，逐日配对当日后来先涨 20% 和先跌 10% 的两组突破样本，模型把前者排在前面的平均比例为 {pc(z.matched)}，共有 {int(z.days)} 个可比较日期，单项近似 95% 区间 [{pc(z.lo)}, {pc(z.hi)}]。在急涨贴高组为 {pc(fast.matched)}，区间 [{pc(fast.lo)}, {pc(fast.hi)}]。该比例是同日排序能力，不是买入成功率。
- 即使等五天确认，仍有追高代价。2024 年起有 {count(confirm.n)} 次原账户仍在现金、站住前高附近、第五日又超过告警日最高并跑赢市场，次开可买。到该开盘已经上涨 {pc(confirm.prior)}，再往后的 20 日和 60 日平均价格变化为 {pc(confirm.f20)} 和 {pc(confirm.f60)}。

### 对称检验

把涨跌门槛都设为 10%，只看实际卖出且突破 60 日前高的股票。以原卖出开盘为起点，随后 20 个交易日中至少 16 个收盘有效。第一张表全期逐笔等权。

| 告警日条件 | 可用次数 | 先涨 10% | 先跌 10% | 两者均未到 |
|---|---:|---:|---:|---:|
| 5 日涨超一成且收盘贴近当日最高 | {count(symmetric.loc["fast","n"])} | {pc(symmetric.loc["fast","up"])} | {pc(symmetric.loc["fast","down"])} | {pc(symmetric.loc["fast","neither"])} |
| 其他 60 日突破 | {count(symmetric.loc["other","n"])} | {pc(symmetric.loc["other","up"])} | {pc(symmetric.loc["other","down"])} | {pc(symmetric.loc["other","neither"])} |

2024 年起按同日、同板块和相似 ATR 占比等量匹配后，各有 {count(matched.loc["run20","n"])} 笔，先做日内平均再各日期等权。急涨贴高组先涨比例差 {pp(matched.loc["run20","diff"])} 个百分点，先跌比例差 {pp(matched.loc["fail20","diff"])} 个百分点。先跌差的单项时间序列区间为 [{pp(matched.loc["fail20","lo"])}, {pp(matched.loc["fail20","hi"])}] 个百分点。主要差异在下跌风险。详见[同日分组明细](balanced_pairs.csv)。

## 2. 三只同日股票

2025-09-15 同时触发低分卖出、60 日突破、成交量低于此前 20 日均量和收盘涨停代理的三只实卖样本。日期经事后选择，用于展示路径分歧。9 月 16 日的实际模拟开盘卖价作为起点。

| 股票 | 成交量倍数 | 告警前 5 日涨幅 | 卖后 20 日 | 卖后 60 日 | 原空仓天数 | 空仓时涨跌 |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(cases)}

![三只股票同日复盘](same_day.png)

禾盛新材直至 2026-01-05 才首次收在原卖价上方至少 20%，并未在最初 60 日满足主升代理。全体空仓涨幅至少一倍的 {count(tail.loc[1.,"n"])} 次操作中，{pc(tail.loc[1.,"over60"])} 的空仓期长于 60 日。长区间拥有更多累积涨幅的机会，不能据此倒推当初应当不卖。

## 3. 实际可尝试的两项调整

1. 当晚市场有至少 80% 的有效股票收在各自 EMA26 下方，且个股也在自身 EMA26 下方，暂缓十个市场日，从第 11 个开盘起尝试卖出。若评分先恢复则撤单。这是普跌条件，不能拿来证明已识别强势突破。
2. 不满足上一条，且告警日成交量至少为此前 20 根日线均量的三倍，收盘严格低于当日最高、最低中点，则把原可卖日的卖出改为收盘前预先安排。第一次开盘本来就不能卖，继续等开盘可卖。若该日收盘也卖不出，再在原有效期内顺延。此时若前一晚评分已恢复则先撤销待卖单。其他信号继续按原版执行。
3. 保持旧告警日历、原恢复条件和首次暂缓处理。通过并行记录原版账本决定何时重新同步，避免提前回补意外改掉后续冷却。观察结束后才知道的分位、涨跌和成交状态不能用于当时决策。

选择收盘有一个可检查的原因。急涨贴高又突破 60 日高的实卖样本，次日可按原计划卖出的组，隔夜平均变化 {pc(f.loc["fast","gap"])}，开盘到收盘 {pc(f.loc["fast","intraday"])}。放量收弱组则是隔夜 {pc(f.loc["volclose","gap"])}，开盘到收盘 {pc(f.loc["volclose","intraday"])}。

- [恒生电子改善案例](saved.png)中，{pos.base_date} 原卖价为 {pos.base_sell:.3f}，改收盘为 {pos.twin_sell:.3f}，同一时点可持股数多 {pc(pos.twin_additional_shares)}。
- [禾盛新材失败案例](worse.png)中，{neg.base_date} 原本可按 {neg.base_sell:.3f} 卖出，改收盘后卖出受限，直到 {neg.twin_date} 才以 {neg.twin_sell:.3f} 卖出。可持股数减少 {pc(-neg.twin_additional_shares)}。

## 4. 账户和交易效果

年化与最大回撤按首批 {count(control.n_x)} 只股票的连续账户分别取中位数。卖飞和保护按全部 {count(control.n_y)} 个原来已完成实卖窗口统计。主候选取消卖出的窗口按一直持有比较，不从分母删除。

| 方案 | 单股年化中位数 | 最大回撤中位数 | 卖飞至少两成 | 卖飞损失降低 | 有利卖出保护保留 | 躲跌一成保留 |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(sim)}

主候选提高年化的股票有 {pc(twin.beat)}，降低的有 {pc(twin.lose)}，其余持平。同股年化差的平均值为 {pp(twin.annual_gap)} 个百分点，中位数为 {pp(twin.paired)} 个百分点。{pc(twin.both_better)} 同时提高年化和减小回撤，{pc(twin.both_worse)} 两项都变差。整体仍有较高回撤。

- 买回价高于卖价的次数由 {count(win.loc["base","up"])} 减为 {count(win.loc["twin","up"])}，其中价格至少高 20% 的次数减少 {count(twin.up20_saved)}，但新增 {count(twin.up20_new)}。空仓中途任一有效收盘或买回时一度涨到 20% 的次数由 {count(e.loc["base","peak20"])} 减为 {count(e.loc["twin","peak20"])}。
- 原本避开至少 10% 下跌的 {count(twin.down10_before)} 笔里，{count(twin.down10_lost)} 笔失去这一档保护，另有 {count(twin.down10-twin.down10_before+twin.down10_lost)} 笔新增保护。只看触发调整的 {count(twin.chosen)} 笔已完成操作，原本有利的对数收益保留 {pc(twin.subset_protect)}，躲跌一成保留 {pc(twin.subset_keep10)}。整体数字很大程度来自没有改变的那批交易。
- 急涨贴高且突破前高的 {count(grp.loc["hot_break","n"])} 个已完成窗口中，主候选实际改变 {count(grp.loc["hot_break","selected"])} 个。针对最棘手的急涨卖飞问题，当前仍不能直接判断该不该免卖。

## 5. 跨期与成本压力

| 历史区间 | 同起点股票 | 原年化 | 候选年化 | 配对平均差（点） | 原回撤 | 候选回撤 | 卖飞损失降低 |
|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(times)}

- 在 2024 年起的复核里，主候选让卖飞至少两成的记录从 {count(late.up20_before)} 变为 {count(late.up20)}。按告警日、板块、5 日涨幅和 ATR 比例分组，随机抽取相同数量做相同改动，候选相比随机每次入选的对数持股增量多 {pp(v.effect)} 个百分点。与不做改动的原版比较，六项统一校正后的 p 值为 {t.loc["twin","p_holm"]:.3f}，证据不足。
- 单独改收盘在 {int(years.loc["close_vol","wins"])}/13 个年段平均收益领先，年段平均只多 {pp(years.loc["close_vol","diff"])} 个百分点。较晚复核期的单项候选每次入选平均对数增量 {pc(t.loc["close_vol","effect"])}，校正后 p 值 {t.loc["close_vol","p_holm"]:.3f}。额外付出 0.30% 的收盘价差后约 {pc(stress.loc["slip30","selected_avg"])}，若全部改到下一次开盘才卖则为 {pc(stress.loc["next_open","selected_avg"])}。改善依赖执行时点。
- 全市场普跌提前买回对最近一段帮助很大，但触发集中在很少的日期。2015 年按年初重启时，极端普跌早回补比原版的年段收益低 {abs(read("yearly").query("rule=='severe' and year==2015").mean_edge.iloc[0])*100:.2f} 个百分点。
- 在全体合格股票的 60 日突破中，另做同日同板块等量配对。2024 年起低分组与分位高于 50 的组在 20 日的均值分别为 {pc(same.loc[20,"low_ret"])} 和 {pc(same.loc[20,"other_ret"])}，较晚期差值区间跨零。这里并不要求当时有仓位。两个阶段缩量、近六日无收盘涨停代理的低分突破共有 474 次，原账户在同一信号真正实卖仅 15 次。要检验新买点需另做买入口径。
- 看过历史后的追加试验中，逐年扩展训练并只保留模型最看好的突破，按训练期第 95 百分位筛选，{int(walk.years)} 年仅 {int(walk.up)} 年有利，少 {int(walk.saved20)} 次两成卖飞，丢失 {int(walk.lost10)} 次一成下跌保护。若卖后 20 日一直未跌破卖价的 95% 且仍处于卖价至上方 10%，分位也已超过 10 就提前恢复，全期年化中位数 {pc(steady.loc["steady20","annual"])}。改用早期样本训练次日开盘与收盘时点模型，训练分布前两成改到收盘，全期年化中位数为 {pc(path.med)}，应按探索性对照解读。

## 6. 复核和局限

- 股价涨跌未扣成本，账户收益已经扣费。每边成本 0.1%，收盘按净清算价值估计，现金不计息。回补后能持有的股数与保留原仓的比例为卖价除以买回价再乘 0.999/1.001。每笔对数比小于零的部分按绝对值汇总为卖飞损失，大于零的部分为保护量。保留率逐笔取新旧保护正值的较小者再汇总，不允许用另一些操作抵销原来的损失。
- 前复权为本地研究序列，报价按上海时间。股价变化以原实卖开盘为基点，包含卖出当日。60 日路径至少要求 48 个报价，按有效收盘检验。两条线均未到的记录不进入配对排序。收盘价仅是预先安排订单的历史估计，不能保证排队或成交。沪市收盘交易机制曾调整，2018-08-20 以前的对照仅作价格敏感性。参见[上交所收盘机制说明](https://edu.sse.com.cn/attention/c/4747950.shtml)。
- 本地数据对退市股、历史 ST、复权异常和停牌的覆盖仍有限。年化统计不满一年不显示。全程、分段和按年重置有样本重叠。研究已经观察过这些历史，主候选与后续探索不应作为未来收益承诺。未下载新行情，未接入交易账户，未改变生产信号。
- 研究动机参考[52 周高点与动量](https://onlinelibrary.wiley.com/doi/10.1111/j.1540-6261.2004.00695.x)、[中国市场触及涨跌停的历史研究](https://arxiv.org/abs/1503.03548)。这些研究不直接提供本次的参数和收益。当前 60 日窗口、涨跌界限、量价门槛是研究设定。

[分期判别力](discrimination.csv) · [同群联动检验](peers/policies.csv) · [年度对照](yearly.csv) · [时间成本压力](sensitivity.csv) · [同日等量匹配](matched_quotas.csv) · [突破组限定操作](breakout_timing.csv) · [全部突破分析](all_breaks/summary.md) · [逐年更新](walk/summary.csv) · [独立成交复核](daily_audit.csv)
"""
    piece="### 卖出后跌过一成，能否等转强就买回\n\n"+"\n\n".join(discount_notes())
    piece+="\n\n[回补与风险](discount/summary.csv) · [分期账户](discount/accounts.csv) · [回补明细](discount/full_fills.csv)\n\n"
    result=result.replace("## 5. 跨期与成本压力",piece+"## 5. 跨期与成本压力")
    extra=minute_notes()
    if extra:
        text="### 原卖出日的五分钟线复核\n\n"+"\n\n".join(extra)
        text+="\n\n[时点统计](minutes/measure.csv) · [全年份覆盖](minutes/coverage.csv)\n\n"
        result=result.replace("## 4. 账户和交易效果",text+"## 4. 账户和交易效果")
    if not (OUT/"same_day.png").exists():
        result=result.replace("![三只股票同日复盘](same_day.png)","[三只股票同日复盘](index.html)")
    for shot in ("saved","worse"):
        if not (OUT/(shot+".png")).exists():result=result.replace("]("+shot+".png)","](index.html)")
    return result


def individual():
    df=read("per_name")
    keep=["symbol","name","start","inception","quoted","base_annual","twin_annual","ann_delta","base_dd","twin_dd","dd_delta",
      "base_sells","twin_sells","base_invest","twin_invest","close_vol_annual","weak10_annual","severe_annual","triple_annual","skip60_annual"]
    v=df[keep].copy()
    v.columns=["股票代码","名称","首个开盘","首批","末日有报价","原版年化","主候选年化","年化差额","原版回撤","主候选回撤","回撤改善",
        "原版卖出数","主候选卖出数","原版持股时间","主候选持股时间","仅放量收弱改收盘年化","仅普跌暂缓年化","极端普跌买回年化","三项组合年化","新高免卖年化"]
    assert len(v)==v["股票代码"].nunique()
    for col in ["首批","末日有报价"]:v[col]=v[col].map({True:"是",False:"否"})
    save(v,"逐股对照")


if __name__=="__main__":
    with study_command(OUT):
        individual()
        result=report()
        (OUT/"结论.md").write_text(result,encoding="utf-8-sig")
        print("note",len(result))
