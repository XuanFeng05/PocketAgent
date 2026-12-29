"""Readable local results and per-symbol CSV, separate from all tracked files."""
from skills_data import *
from preserve import ARCHIVE


def consolidate():
    u=pd.read_parquet(OUT/"reentry_long.parquet")
    a=u[u.rule=="middle"].sort_values("s").set_index("s")
    b=pd.read_parquet(OUT/"continuous.parquet")
    d=a[["symbol","name","start","years","cohort","quote_end","held","annual","dd","ret","exposure","base_annual","base_dd","base"]].copy()
    d.columns=["代码","名称","开始日","观察年数","是否首批","末日有报价","末日持股","恢复年化","恢复回撤","恢复累计","持股时间",
               "持有年化","持有回撤","持有累计"]
    d["年化差额"]=d["恢复年化"]-d["持有年化"]
    d["回撤改善"]=d["恢复回撤"]-d["持有回撤"]
    for key,title in [("C_avoid","固定暂避"),("C_buy","只买高分"),("b80","普跌后买入")]:
        x=b[b.rule==key].set_index("s")
        d[title+"年化"]=x.annual;d[title+"回撤"]=x.dd
    events=pd.read_parquet(OUT/"recovery_intervals.parquet")
    v=events[~events.initial&events.closed]
    d["完成往返"]=v.groupby("s").size()
    d["买回股数增加次数"]=v[v.gain>0].groupby("s").size()
    d["卖出未买回次数"]=events[~events.initial&~events.closed].groupby("s").size()
    for k in ["完成往返","买回股数增加次数","卖出未买回次数"]:d[k]=d[k].fillna(0).astype(int)
    d["往返有利占比"]=safe(d["买回股数增加次数"].to_numpy(),d["完成往返"].to_numpy())
    assert (d["完成往返"]+d["卖出未买回次数"]==a.sells).all()
    assert abs(d["是否首批"].sum()-read("risk_summary").query("group=='initial' and rule=='middle'").iloc[0].n)<1.e-9
    assert len(d)==d["代码"].nunique()==len(a)
    for k in ["是否首批","末日有报价","末日持股"]:d[k]=d[k].map({True:"是",False:"否"})
    d["观察年数"]=d["观察年数"].round(4)
    save(d.round(8),"个股连续回测")
    return d


def build():
    d=consolidate()
    current=read("risk_summary").query("group=='initial'").set_index("rule")
    base=current.loc["hold"];main=current.loc["middle"]
    ref=read("continuous_summary").query("group=='initial'").set_index("rule")
    old=read("recovery_control").set_index(["period","ref"])
    pairs=old.loc[("later","other")]
    y=read("recovery_cash").set_index("group").loc["all"]
    buy=read("recovery_entry").query("group=='all' and h==20").iloc[0]
    rules=read("signals_summary").query("model=='C' and period=='test' and h==20").set_index("side")
    rank=read("family24").query("model=='C' and item=='priority' and side==1").iloc[0]
    extra=read("price_windows").set_index("atr")
    price=read("price_long").query("group=='initial'").set_index("rule")
    info=obj("reconcile")
    older=old.loc[("earlier","other")]
    missing=read("continuous_quarantine")
    withdrawn=read("risk_summary").query("group=='terminal_zero' and rule=='middle'").iloc[0]
    later=read("risk_summary").query("group=='later' and rule=='middle'").iloc[0]
    def original(label,key):
        r=ref.loc[key]
        return f"| {label} | {r.cagr_med:.2%} | {r.draw_med:.2%} | {r.invest:.2%} | {r.beat:.2%} |"
    def sample(code):
        v=d[d["代码"]==code].iloc[0]
        return (f'| {v["名称"]} {code} | {v["开始日"]} | {v["持有年化"]:.2%} | {v["恢复年化"]:.2%} | '
                f'{v["持有回撤"]:.2%} | {v["恢复回撤"]:.2%} | {v["买回股数增加次数"]} / {v["完成往返"]} |')
    cases=read("focus_recovery").set_index(["symbol","exit_signal"])
    a=cases.loc[("002230.SZ","2022-03-15")]
    b=cases.loc[("002290.SZ","2025-09-15")]
    seen=obj("verified")
    apath="../research_archives/"+ARCHIVE.name
    report=f"""# 个股交易研究第一轮

**最值得留下的是已有持仓的风险提示。** 低分时暂避，回到全市场上半区才买回。首批 {int(main.n):,} 只股票中，{main.beat:.2%} 跑赢自身持有，{main.together:.2%} 同时提高年化并减小最大回撤。回撤中位数还有 {abs(main.draw):.2%}，同时达到年化至少 20%、回撤不超过 15% 的有 {int(main.joint)} 只。它是研究候选，尚缺新行情验证。

[按股票复盘与盲测](index.html) · [全部个股比较](个股连续回测.csv) · [上一轮结论]({apath}/结论.md) · [上一轮完整归档]({apath}/market_attribution_20261127.zip)

## 已经持有一只股票，怎么处理

- 每个收盘对合格沪深股票计算 41 项量价、波动、位置和相对强弱特征。用历史训练的岭回归给分，当天横向排名。第 10 百分位指排在靠后的一成，不能解读为下跌概率。
- 当分位不高于 10，下一开盘尝试卖出。每只股票同向 20 个市场日只取首条，空仓期间也计时。卖出被锁时最多尝试至第 19 个开盘。缺少评分时不产生新的评分信号。
- 暂避后，首次看到收盘分位严格超过 50，下一开盘尝试买回。若买不了，等之后再次满足且可成交。没有固定回补期限。全程不做空、不加杠杆、不换股。费用每边 0.1%，现金收益为零，收盘账面价值已扣预计退出费用。
- 连续账户以首个合格且次开可交易的日期起算，默认建立持仓。首次即低分则先留现金。另测从现金开始等首次超过中位数建仓，首批年化中位数 {current.loc["cash","median"]:.2%}。

## 不重置资金的连续回放

2019-01-03 至 2026-11-27。首批 {int(main.n)+int(missing.first_cohort.sum()):,} 只中有 {int(missing.first_cohort.sum())} 只遇到复权隔离，统一排除。每只股一个账户，表内年化、回撤分别取中位数，持股时间取平均。全市场等权组合与典型单股的风险不同。

| 方案 | 年化中位数 | 最大收盘回撤中位数 | 持股时间 | 跑赢持有占比 |
|---|---:|---:|---:|---:|
| 一直持有 | {base["median"]:.2%} | {base.draw:.2%} | 100% | — |
{original("只买前 10%，持有 20 日","C_buy")}
{original("后 10% 暂避 20 日","C_avoid")}
| 后 10% 暂避，超过中位数买回 | {main["median"]:.2%} | {main.draw:.2%} | {main.invest:.2%} | {main.beat:.2%} |
{original("市场至少八成个股低于 EMA26 后买入 20 日","b80")}

另有 {int(later.n):,} 只较晚加入、历史至少三年的股票，候选方案与一直持有的年化中位数分别为 {later["median"]:.2%} 和 {later.base:.2%}。起止日期各异，单独列示。包含短历史在内，可复核的连续账户共 {len(d):,} 个。

## 个股提示是否有独立价值

每年初重新选同一批合格股票，每股初始资金相同。先股间平均，再各年等权。2019—2026 年共 {int(pairs.n):,} 个股票年度，2026 年为未满年度。这一口径衡量每年独立重启的收益，与上表的年化不同。

| 账户 | 各年平均收益 | 日内持股时间 |
|---|---:|---:|
| 一直持有 | {old.loc[("later","hold"),"control"]:.2%} | 100% |
| 事先排定每 80 日暂避 20 日 | {old.loc[("later","blind"),"control"]:.2%} | {old.loc[("later","blind"),"other_exposure"]:.2%} |
| 用相似股票的提示操作同一只股票 | {pairs.control:.2%} | {pairs.other_exposure:.2%} |
| 用本股提示操作 | {pairs.ret:.2%} | {pairs.exposure:.2%} |

相似股在年初依板块、成交额、波动和此前评分排定，每只取 8 组时钟。候选方案比跟随相似股多 {pairs.edge*100:.2f} 个百分点，{int(pairs.years_better)} / {int(pairs.years)} 年领先。比持有多 {100*old.loc[("later","hold"),"edge"]:.2f} 个百分点，{int(old.loc[("later","hold"),"years_better"])} / {int(pairs.years)} 年领先。2014—2018 年按当时可用历史重建，本股 {older.ret:.2%}，相似股 {older.control:.2%}。早期数据也用于后期模型训练，仅作跨时期复核。

## 卖出和买回分别判断

- 实际卖出并完成买回的 {int(y.n):,} 次中，扣费后能买回更多股的有 {int(y.saved):,} 次，占 {y.win:.2%}。按每次原卖出金额衡量，有利时平均节省 {y.positive:.2%}，不利时平均少赚 {abs(y.negative):.2%}。中位空仓 {y.median_wait:.0f} 日，{y.over60:.2%} 超过 60 日。另有 {info["pending"]-info["initial_and_open"]:,} 次卖出仍未买回，{info["initial"]} 次为首次暂缓建仓。未完成记录不计入往返胜负，计入连续净值。
- 成功买回后再持有 20 日，按日期等权，净收益 {buy.net:.2%}，胜率 {buy.win:.2%}，相对同日股票差 {100*buy["diff"]:+.2f} 个百分点，单项 95% 区间 [{100*buy.lo:+.2f}, {100*buy.hi:+.2f}]。含首次暂缓后的买入。要从空仓找新买点，尚不能只靠评分恢复。
- 每股独立取高分买点，20 日净收益 {rules.loc[1,"net"]:.2%}，胜率 {rules.loc[1,"win"]:.2%}，只比同日 15 只相似股多涨 {100*rules.loc[1,"peer_diff"]:.2f} 个百分点。低分股同期比相似股少涨 {100*rules.loc[-1,"peer_diff"]:.2f} 个百分点。
- 原策略候选池每天最多挑五只，联合排名比等概率挑选的每名额净收益高 {100*rank["diff"]:.2f} 个百分点。真正有选择余地的只有 {int(rank.n)} 天，24 项校正后 p 值 {rank.holm:.3f}，此项只作探索。

## 两个相反案例

| 股票 | 连续起点 | 持有年化 | 暂避年化 | 持有回撤 | 暂避回撤 | 多买回 / 完成 |
|---|---|---:|---:|---:|---:|---:|
{sample("002230.SZ")}
{sample("002290.SZ")}

- [科大讯飞的 K 线](review.png)中，{a.exit_date} 卖出，{a.back_date} 买回，价格变化 {a.change:+.2%}，同一笔钱扣费后可多买回 {a.share_ratio-1:.2%}。买回后 20 日股价变化 {a.r20:+.2%}。
- [禾盛新材的 K 线](miss.png)中，{b.exit_date} 卖出，{b.back_date} 买回，股价变化 {b.change:+.2%}，可买回股数减少 {1-b.share_ratio:.2%}。买回后 5 日股价变化 {b.r5:+.2%}。两个区间特意选作成败对照。

## 哪些改法不值得默认启用

- 回补门槛改为第 40 或第 60 百分位，年化中位数分别为 {current.loc["return40","median"]:.2%} 和 {current.loc["return60","median"]:.2%}。强制在 60 日尝试买回为 {current.loc["restore60","median"]:.2%}。
- 价格收盘超过原卖价加 1 个 ATR14 就提前买回，原窗口里 {int(extra.loc[1,"early"]):,} 次会提前，只有 {int(extra.loc[1,"saved"]):,} 次更便宜。重新计算全部进出，1 倍和 2 倍 ATR 的年化中位数分别为 {price.loc["atr1","annual"]:.2%} 和 {price.loc["atr2","annual"]:.2%}，回撤分别为 {price.loc["atr1","dd"]:.2%} 和 {price.loc["atr2","dd"]:.2%}。
- 把买卖费用提高到每边 0.3%，年化中位数 {current.loc["fee3","median"]:.2%}。延迟一天执行为 {current.loc["lag_one","median"]:.2%}。把样本末日没有报价的持仓全部记为零，仍有 {withdrawn.beat:.2%} 跑赢持有。这些压力测试无法补齐缺失的退市历史。

## 复核口径与局限

本机沪深前复权日线。起始价格和交易限制用本地原价代理，资格要求原价至少 2 元、20 日成交额代理至少 3,000 万元、近期有连续报价。日频无法恢复排队、全部历史 ST 状态、整手、滑点和冲击成本。停牌采用末次有效收盘估值。实际账户可能面临更差成交。个股结果仅作历史研究。

每年重估仅使用 2011 年起、当年之前已经完整走完的训练标签。预先确定的 24 项主检验采用市场日聚合、[Newey–West 标准误](https://www.nber.org/papers/t0055) 和 Holm 校正。卖后恢复、阈值、账户对照是看过结果后的追加研究，有[反复筛选的风险](https://www.nber.org/papers/w20592)。这段历史已经反复使用，不能代替未来留出样本。

上轮归档 {seen["base"]["files"]} 个文件已经逐一核对。新页面 {seen["ticker"]["stocks"]:,} 只股票、{seen["ticker"]["events"]:,} 个区间的价格与账本已经核验。个股 CSV 的收益率、回撤和占比用小数表示，年化不足一年留空。

[预先确定的 24 项检验](family24.csv) · [年初账户对照](recovery_control_years.csv) · [抗干扰对照](risk_summary.csv) · [逐次买回](recovery_entry.csv) · [两个案例](focus_windows.csv) · [原始验证记录](verified.json)
"""
    (OUT/"结论.md").write_text(report,encoding="utf-8-sig")
    print("summary",len(d),len(report))


if __name__=="__main__":build()
