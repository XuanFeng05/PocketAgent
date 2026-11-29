# 本地复现和个股查询

本目录针对同一只股票的独立账户。使用上一轮已建立的沪深股票清单、股本变迁、本地前复权面板和招商／通达信的原始日线。行情、逐股数据表及网页保留在运行目录，不会重写导入数据库。

在仓库根目录使用 x64 Visual Studio Developer PowerShell 和项目 Python：

```powershell
.venv/Scripts/python.exe plans/universal_stock_rules/reproduce.py
```

运行会编译 C++17 程序，重新生成研究衍生文件、独立重建旧历史并回放。通过 `--packet` 可只检查现有结果。运行目录为 `runtime_layer/reports/all_ashare_20261129/universal_stock_rules`。查询入口为其中的 `stock_lookup.html`，双击即可离线按股票代码看六种对照，不需要工作台服务。`individual_stock_results.csv` 提供逐股明细，`stock_lookup.parquet` 为更多规则的查询底表。网页还包括 1997–2003 单列及各股首次就绪至样本终点的连续结果；不同窗口可能重叠。查看指定股票的交易可运行 `.venv/Scripts/python.exe plans/universal_stock_rules/trace.py 002290.SZ --period main`。

| 研究问题 | 记录或输出 |
|---|---|
| 横截面的“盈利”分母是什么？ | [所有开户和行情状态](primary_coverage.csv)、[分板块与期中就绪](coverage.csv) |
| 不同时间都能赚钱吗？ | [逐年从现金开始](primary_years.csv)、[历史相交股票](primary_same_names.csv)、[另一年代](reserved_summary.csv) |
| 哪些账户会亏？ | [明确反例](primary_cases.csv)、[持有原股上涨或下跌的诊断](underlying_conditions.csv) |
| 节后效果会不会恰好碰上了某些交易日？ | [按年等权的等长度随机窗口](placebo.csv)、[逐次节日](holiday_events.csv) |
| 结果是否只靠一个事件？ | [真正禁止入场后重跑](primary_omission.csv)、[平均贡献](primary_events.csv) |
| 能否提高投入或保护本金？ | [同股共享现金](wallet_summary.csv)、[安全垫仓位](risk_budget.csv)、[整手最低费与资金门槛](lot_stress.csv) |
| 不同入场和卖点有什么差别？ | [单规则](summary.csv)、[日历](calendar_summary.csv)、[资金各半](pair_summary.csv)、[频率](frequency.csv)、[限价](limits.csv)、[分批止盈](profit_exits.csv) |
| 模拟正确性如何核对？ | [独立算法验证](validation.json)、[输入与汇总文件哈希](verification.json)、[多时期筛查](breadth_frontier.csv) |

`mode=0` 是正成交量、单边 10 个基点，`mode=1` 单边 20 个基点，`mode=2` 单边 10 个基点并加上一字板及 60 日停报估值压力。整手与最低费单独列于 `lot_stress.csv`。`nav` 的初始值 1，`median` 是各股各自累计收益的中位数；`positive_rate` 是有正净收益的股票比例。`annual20_dd15` 逐股检验年化严格超 20%、最大回撤不超过 15%；2026 年内未填全年目标。`risk_budget.csv` 的 `multiple=0` 表示只动用初始本金 10% 的固定风险子账户，1、2、4 为安全垫倍数。成交笔数按每份资金的一侧计，两个时钟同日交易时会分别计数。没有逐股汇总成可交易的跨股票资金账户。
