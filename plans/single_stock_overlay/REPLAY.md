# 本地复现

本研究使用上一轮同股回测生成的行情面板、按交易日计算的市场上涨比例、沪深交易日历和前复权公司行为处理。先完成[上一轮本地输入构建](../universal_stock_rules/REPLAY.md)。逐股行情、逐笔交易和可查询网页均保存在 runtime_layer 内。已归档的原始文件、特殊股本事项和上市退市覆盖决定历史可评估范围。

在 Windows x64 Visual Studio Developer PowerShell 的仓库根目录执行：

~~~powershell
.venv/Scripts/python.exe plans/single_stock_overlay/reproduce.py
~~~

只核对已有结果、输入身份及真实浏览器操作：

~~~powershell
.venv/Scripts/python.exe plans/single_stock_overlay/reproduce.py --verify
node plans/single_stock_overlay/test_lookup.cjs runtime_layer/reports/all_ashare_20261129/universal_stock_rules/idle_study/stock_comparison.html
~~~

离线网页支持六位股号和交易所后缀，可以切换累计净收益、年化、最大日终回撤。候选、旧规则、共用账户 75% 和持有原股在同一行比较。窗口内缺少报价、预热不足、期中才就绪分别显示。

| 核对内容 | 入口 |
|---|---|
| 主要结论、规则和未达标结果 | [研究报告](RESULTS.md) |
| 资金各半；完整日历和公历替代时点 | [节前规则](BEFORE_CLOSE.md) · [成交压力](candidate_stress.csv) |
| 整手与最低费用 | [不同本金](capital_stress.csv) |
| 提高仓位；资金约束 | [设计](SAME_CAPITAL.md) · [全部结果](budget_results.csv) |
| 上市时段、个股和板块 | [分组](per_board.csv) · [示例](example_stocks.csv) · [同股对照](paired_alternatives.csv) |
| 可疑事件影响 | [逐次撤去](candidate_exclusions.csv) · [同年普通日期](matched_summary.csv) |
| 账本和输入 | [多时期独立回放](candidate_validation.json) · [共用资金](budget_checks.json) · [输入与结果哈希](verification.json) |

primary 窗口名 main 对应 2022–2025，extension 只覆盖 2026 年初至 11 月 27 日。sample=inception 或 ready 表示期初就绪；持续期间曾有日线用 all 或 observed。全库连续结果使用 lifetime 的 all 或 observed。更早的年度学习日历实验从 2004 年开始。before_results 的 style=1、mode=0 是各半资金和单边 0.10% 成本，nat_pre_both 为节前改动，spring 为原版。positive_rate 指有正净收益的股票占比。orders 合并记两份账户的买和卖各一笔；判定为持仓日以日终敞口为准。平均股票仓位与持仓日数使用不同分母。

最终复算按原规则先处理开盘和盘中触发的可卖旧仓，再处理日历规定的收盘动作；抛售反弹仍遵守 T+1。同一子账户如果因停牌延后到开盘才卖，跳过当天的新买单。逐股比对发现过 002297.SZ 在 2018-02-13 复牌时的这个边界，已统一日历引擎和分批引擎。两套不同实现比对 32 组完整个股截面，覆盖净值、最大日终回撤和成交笔数。资金不足一年不计算年化；对收益恰为零的短历史账户也显式排除，避免把零带入长期年化中位数。
