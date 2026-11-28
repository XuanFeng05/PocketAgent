# 复现与核验

在 PocketAgent 的 x64 Visual Studio Developer PowerShell 中运行下面命令。脚本使用项目 Python、MSVC、Windows PowerShell 和 .NET 制图。行情来自上一轮 `all_ashare_20261129` 归档、TDX 原始行情分片及前复权面板。复现时也用到上一轮截图窗口和 2026 延续期的逐股 CSV，以核对重新编译后的一致性。

```powershell
.venv/Scripts/python.exe plans/indicator_selection/reproduce.py
```

生成文件存入 `runtime_layer/reports/all_ashare_20261129/indicator_selection`，可执行文件在 `runtime_layer/tmp`。复现脚本会重算这些研究衍生文件和本目录的结果表。整个作业只读原始行情。使用其他存储位置时，原始归档与此前研究的路径合同见 [已有的全市场运行说明](../all_ashare/REPLAY.md)。

截图曲线核对还读取本地保存的可见曲线像素坐标。如在新环境中从原图复现，用 `--screenshot "原图路径"` 传入本次 1212×2616 的招商截图；提取器使用带 Pillow 的系统 Python 3.12，只在本地保存坐标。计算收益的其余阶段使用项目 Python。[图上横线及退出规则](broker_paths.csv) · [收盘高点止损逐股结果](peak_stock_summary.csv) · [相同名单的临近模型账户对照](peak_accounts.csv)

| 要检查的问题 | 代码与证据 |
|---|---|
| 截图的一年、前复权股价和成交规则 | [前轮复盘](../stock_indicator_replay/RESULTS.md)，本轮重编原引擎；截图期与延续期完整逐股结果哈希相等 |
| 行情是否一致、选择时能否看到未来 | `data.py` 核对所有原始股票分片；`audit_inputs.py` 核对指标、季度现金流、截断前缀；`prefix_test.py` 物理截掉 2021 年后的行情、信号、排名时间表并重跑 |
| 是否能挑到随后赚钱的股票 | [逐季结果](quarter_diagnostics.csv)、[统计检验](factor_tests.csv)、[年初名单和命中](annual_hit_rates.csv) |
| 有限资金与频率 | [分期账户](account_results.csv)、[逐年账户](annual_results.csv)、[月末滚动三年](rolling_summary.csv)、[分市场状态](regimes.csv) |
| 收益来源与实际费用 | [同股被动持有](passive_comparison.csv)、[整手费用压力](passive_stress.csv)、[前三只盈亏贡献](concentration.csv)、[退出规则消融](exit_ablation.csv) |
| 结果对优先级与模型选择的依赖 | [同名单优先级测试](priority_stress.csv)、[冻结的年度选择](annual_choices.csv)、[扩大候选后的结果](expanded_walk.csv) |
| 每笔和每日是否对账 | `ledger.py` 重建全部主运行和滚动选择账本；`audit_orders.py` 独立执行覆盖所有六个指标、排序、开关、限仓、费用模式的子集；[验收记录与文件哈希](verification.json) |

## 字段

`cagr`、`total`、`mdd` 为小数形式的年化、期间累计和日终峰谷最大回撤；2026YTD 年内表只给累计。`end_cash` 和 `fees_on_initial` 是以区间起点净值归一的期末现金和费用，`exposure` 为日均股票仓位。`turnover` 是逐日买卖金额之和相对于当日开盘净值的累计双向换手。`blocked` 包含未能按约束下单的情况。沪深 300 为价格指数参考，买卖笔数及费用列为零。

政策键按“指标／排序／仓位或频率约束／单边费用”组成。排序包括 `efficiency`（63 日净方向效率）、`low_vol`（63 日历史波动最低）、`past_rule`（该股同指标过去四个季度的连续净值回报）、`pool`（整个可选池）、`random_1…10`（相同数量和入选条件的固定散列名单）。`weekly` 为整个账户每周最多开一笔，`gate` 为上月末市场均线门槛，`risk` 为按风险距离缩仓，`combined` 三项合用。`10` 表示单边 10 个基点，`_stress` 加受限撮合，`_lots` 还加入原价整手与最低费用。截图年和部分年份采用过期历史数据进行回顾，各种配置之间共享行情。

年度稀有事件统计以股票年为单位，`total20_dd15` 在完整年度表示自然年期间收益超过 20% 且回撤至多 15%；在 2026 延续段表示该年内累计收益达到同一阈值。联合计数不构成组合收益。分组表中 `q1` 是按策略偏好排名最高的 20%，`q5` 排名最低。相对收益以同期同股扣费持有作对照。优先级敏感性表的 `seed=0` 是原来的排序，1 至 10 是事先固定散列。
