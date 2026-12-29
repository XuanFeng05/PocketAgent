# 突破还是过热 · 已有持仓的卖点研究

这项研究受前一轮 [stock_skill](../stock_skill/README.md) 的低分暂避账户启发。评估目标是减少卖出后错过的大涨，同时明确哪些原本避开的下跌又回到了账户中。研究脚本只在本机运行，没有交易接口。正式评分和旧研究保持原状。

## 查看本机结果

打开 runtime_layer/reports/breakout_guard_20261127/index.html。三个同日样本和三只补充个股直接嵌入页面。其余股票按需读取同目录 replay 中的小文件，并复用兄弟目录 stock_skill_20261127/ticker 中的日线。移动页面时需保留相对目录结构。浏览器需要支持 DecompressionStream 的 deflate 格式。复盘页支持输入股号或证券名，也可用文件地址加 #002230/2022-03-15 定位到一笔告警。

- “同日突破”先遮住未来，再对照不同期限下的价格表现。样本日期特意选择来展示不同结局。
- “逐笔复盘”展示原本卖出和候选操作的区别，比较可买回股数、持续净值和最大回撤。价格使用前复权序列。
- “全样本检验”同时记录未改、推迟、收盘卖出、提前买回和直接免卖对照。13 个年段独立重置的收益差与连续账户年化分开。
- “口径与限制”说明信息时点、委托时机、备选规则及主要证据文件。结论.md 有更详细的解释，逐股对照.csv 中收益和回撤为小数格式。

## 顺序与预先决定的事项

1. [检验口径](PROTOCOL.md) 约定原股、原时间、两端风险和对照。原始告警以 C 分位不高于第 10 百分位为条件，前后至少相隔 20 个市场日，空仓期间也消耗间隔。恢复要严格高于中位数。单股、无杠杆，主口径每边 0.1%。
2. 开发期 2019—2023。研究 [量价](volume_design.md)、[价格结构](structure_design.md)、[同群扩散](peer_design.md) 和 [卖后确认](reentry_design.md)。开发期末重新计算合格股票与已成熟收益。几项分支复核沿用之前完整股票名单，日期分母可能与主程序不同。
3. [账户与判据](LOCK.md) 固定后，评估 2024 年起较晚期间、2014—2018 较早期间、完整连续时段以及每个自然年。较早时期也曾作为后续训练资料。不能把这些历史当作另一份全新的留出数据。
4. [补充问题](SUPPLEMENT.md)、[未经过风险筛选的全部突破](all_breaks_design.md)、[个股分位恢复](personal_protocol.md)、[空仓判断过期](STALE.md)、[高分选择的逐年复核](WALK.md) 均为追加研究。20 日对称障碍和方向分数的同日配对也属于追加的诊断。它们不参与六项主要比较的校正。

## 计算方法

- guard_data.py 从既有面板重建指定日期范围内的虚拟基准账户。它按收盘产生告警、按此后可交易的开盘卖出、按每日重新确认的恢复条件买回。起初暂缓建仓、原实卖后未买回、已完成操作分别标记。
- guard_features.py 将告警当晚可知的特征和次日起才知道的观察结果分开存储。盘中最高和最低是单精度缓存，使用价格百万分之一吸收相等的微小误差。收益触线用 1e-10 的数值容差。基础成交量比为当日成交股数除以前 20 日均量。
- guard_ops.py、guard_accounts.py 和 policies.py 先比较同一原卖出到买回区间，再算每只股票的实际持股数、现金、每日收盘净值和回撤。延后卖出和提前买回仍与原账户时钟对齐。改收盘的候选由告警日晚间决定，原开盘一旦具备可卖许可才进入当天收盘的尝试。原开盘持续受限时保留原委托有效期。收盘受阻后的待卖单在出现恢复评分时先撤销。窗口内无需实际卖出时直接保留股票。
- audit_live.py 用独立逐日状态机再次演算六个账户版本，逐笔比较订单、终值、暴露时间和回撤。matched.py 比较同日、同板块、相近近期波动和涨幅下采用同等数量调整的期望。stress_guard.py 重放不同费率、时点、成交限制和空仓内峰谷。
- separation.py 的同日排序指标使用各日 Mann–Whitney 排名，相同时计半分。只比较当日两种结果都存在的样本，按市场日等权。事件收益不直接折算年化。
- 核心样本为旧版已有持仓。全体有效股日的突破实验另行去重、分档并检查次开许可。不可将新买机会直接视为已有持仓的卖出豁免证据。

## 离线运行

使用已有项目虚拟环境以及 stock_skill_20261127、market_attribution_20261127 等本机历史结果目录。需要旧版正式价格面板、技术缓存、年度评分、复权隔离、原始交易台账及图表分片。仓库的代码不包含行情，也不会自行下载。默认只列出步骤。

~~~powershell
.\.venv\Scripts\python.exe -B -X utf8 plans/breakout_guard/run_guard.py
.\.venv\Scripts\python.exe -B -X utf8 -m pytest -q -p no:cacheprovider plans/breakout_guard/test_guard_clock.py
~~~

完整重建会在独立的本轮研究目录更新派生结果。在已生成前置阶段时，可单独运行某阶段。浏览器检查需要本机 Playwright 和 Edge，不自动安装。

可选的五分钟线复核使用本机通达信和其他既有未复权分钟文件。它逐日核验 48 个时点、价格、成交量以及与日线复权后的比例。单独运行 --only minutes 后再从 viewer 更新页面，也可以直接使用 --from-stage minutes。缺少可用分钟记录时仅保留覆盖统计。后续重建若未指定 --minutes，会复用已生成并与当前卖出记录相符的分钟核对。

~~~powershell
.\.venv\Scripts\python.exe -B -X utf8 plans/breakout_guard/run_guard.py --rebuild --minutes --browser
.\.venv\Scripts\python.exe -B -X utf8 plans/breakout_guard/run_guard.py --only minutes
.\.venv\Scripts\python.exe -B -X utf8 plans/breakout_guard/run_guard.py --from-stage viewer --browser
.\.venv\Scripts\python.exe -B -X utf8 plans/breakout_guard/run_guard.py --only verify
~~~

使用新的[研究存储管理机制](../../docs/RESEARCH_STORAGE.zh-CN.md)，最外层运行器在所有步骤完成后统一处理本轮生成的工作文件。所需历史输入、旧策略、交易记录和研究图表不被清理。脚本输出均在 Git 忽略的 runtime_layer 下，报告和逐股明细只留在本机。

## 结果文件导航

| 文件或目录 | 内容 |
|---|---|
| full、dev、late、early | 分期账户和事件对照。review.csv 合并表的 n_x 为账户数，n_y 为原版已完成实卖操作数 |
| full/trades.parquet、full/ledgers.parquet | 单股账户结果和全部原告警的候选交易记录 |
| yearly.csv、yearly_summary.csv | 每年重启对照和去最佳年份检验 |
| balanced_barriers.csv、balanced_pairs.csv | 对称涨跌路径与同日匹配 |
| where_helped.csv、window_counts.csv、excursions.csv | 卖飞改善的来源、不同阈值、持有和空仓期间峰谷 |
| sensitivity.csv、nearby.csv、influence.csv、matched_quotas.csv | 摩擦、参数邻域、集中度和随机对照 |
| all_breaks、volume、structure、peers、reentry | 独立研究分支 |
| stale、walk、time_model | 持续空仓、逐年更新和卖出执行模型 |
| discount | 九折回补和其他限价对照、逐日独立重放、原时钟与开放新卖单的对比 |
| minutes | 逐笔分钟覆盖、同日同板块对照和卖出日各时点的变化 |
| daily_audit.csv、checked.json | 成交核对、图表数据包、训练边界和链接验收 |
