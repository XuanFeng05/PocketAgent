# 按单只股票评估交易时机

本目录是一轮单独的离线研究。原版市场择时保留在 ../market_attribution，既有策略、下载配置和交易工作台不受影响。程序仅读取本地已完成的沪深前复权历史，样本截止 2026-11-27。只处理历史算例，不会调用模型服务、行情下载或券商接口。

## 怎样查看

在本地打开 runtime_layer/reports/stock_skill_20261127/index.html。保留同级 ticker 目录，两个关注案例还内嵌在页面中。网页不需要启动服务。浏览器须支持 DecompressionStream 的 deflate 格式，已在本地 Edge 无网环境下测试。

- 个股复盘可输入股号或名称。观察窗口包括触发日、实际卖出、买回和周边行情。切换全程、卖出附近、买回附近，或用方向键逐日查看。表格可以筛选和本地导出。已有持仓的暂避结果按能否买回更多股评估。
- 遮住后市只显示观察日收盘和之前的行情，回答后显示固定期限的机会成本。独立练习题不继承连续账户的暂避时钟。记录只留在当前页面。
- 全样本检验同时列出逐股连续回放、年初重置账户、相似股票的信号时钟和固定交易日程。规则与限制解释分位、成本、未完成窗口和历史数据缺口。
- 结论.md 与个股连续回测.csv 位于同一目录。CSV 的比例列以小数保存，年化只对观察至少一年的账户计算。不同标的的起点可能不同，整个期间持有同一股票，不能用事后表现最好的股票拼凑账户。

## 研究顺序

在查看第一轮结果前固定了 [主检验](PROTOCOL.md) 和 [特征定义](DESIGN.md)。[单股持有](SECOND_PASS.md)、[提前买回与历史复核](CHECKS.md) 及 [价格回补](PRICE_GUARD.md) 为后续探索。主检验中，四种模型、两个方向、三类基准共 24 项进行双侧 Holm 校正。后续探索没有新样本来独立确认。调整股票范围、评分或门槛时需另存版本，避免把同一段历史的反复比较当成独立复现。

- 训练逐年扩展，从 2011 年开始累计，剔除结果尚未成熟的 20 日标签，按日等权。主要历史回放自 2019 年起，另用当时已有资料重建 2014—2018 年的模型。早期时期参与了后期训练，二者不能算两份互不相关的新资料。
- 每股每日按合格股票横向排名。分位不高于 10 提示风险，20 个交易日内同方向只取第一次，成交受阻和空仓期间也占用间隔。尝试从次开卖出到第 19 日开盘，过期后等待下一次风险提示。卖出后等评分严格高于中位数，次开尝试恢复。买回受限则等下一可买且仍符合条件的开盘。
- 这里假设原来想持有一只股票，从该股首个合格且可执行的开盘起开始比较。若第一晚已是低分则先留现金。只持该股或现金，费用每边 0.1%，不含整手、现金利息、资金冲击和完整的历史 ST 信息。当前本机历史不能保证纳入全部退市股。
- 相似股票配对以当时已知的板块、流动性、波动与评分历史确定。回放相似股提示时，买卖的是原股票。固定排班和同股循环平移属于两个不同的对照，后者只用于解释事后持股天数的影响。
- 主报告区分了账户年化、每年等权收益、逐笔收益、各日等权事件收益和买回股数。末日无报价以最后有效报价估值，另作记零压力测试。无法核对复权的区间不进入连续组，同时记录排除数量。
- 核验包括独立逐事件搜索、重复计算净值及成交、原数据特征抽查、训练日期和全部离线图表账本。时间序列标准误采用 [Newey 与 West 的方法](https://www.nber.org/papers/t0055)，反复比较的局限参见 [Harvey、Liu 与 Zhu](https://www.nber.org/papers/w20592)。

## 本地复现

需要现有项目的 NumPy、pandas、PyArrow 环境和已生成的交易日历、特征、复权股价、标的表及历史信号。主要输入来自 runtime_layer/reports 下的 market_attribution_20261127、factor_increment_20261127、turning_signals_20261127、signal_pairs_20261127 以及这些脚本原有的本地依赖。单独克隆代码不含任何行情、账户结果或页面数据。当前脚本绑定上述历史快照，更换截止日期需同步更新年份、缓存与分组。

在仓库根目录执行以下命令，第一条只显示各阶段，第二条只运行合成数据测试。

~~~powershell
.\.venv\Scripts\python.exe -B -X utf8 plans/stock_skill/run_study.py
.\.venv\Scripts\python.exe -B -X utf8 plans/stock_skill/test_stock_skill.py
~~~

全部历史依赖已存在时，重建会更新本轮派生结果。原市场归因归档如果已经存在，只检查校验值。不同阶段独立运行，防止多个历史矩阵长时间占用内存。只需刷新说明和网页可以直接选择 publish_local。

~~~powershell
.\.venv\Scripts\python.exe -B -X utf8 plans/stock_skill/run_study.py --rebuild
.\.venv\Scripts\python.exe -B -X utf8 plans/stock_skill/run_study.py --only publish_local
.\.venv\Scripts\python.exe -B -X utf8 plans/stock_skill/run_study.py --only checks
~~~

可用 --from-stage 从指定阶段开始，包括该阶段。阶段依次为 archive、model、alerts、positions、history、stocks、checks、publish_local。前面的阶段必须已经生成对应的本地文件。测试网页另需本机已有的 Playwright 和 Edge，必要时通过 EDGE_BIN 指定浏览器路径。该检查不会下载浏览器。

~~~powershell
node plans/stock_skill/check_stock.cjs
~~~

结果文件通过仓库现有 runtime_layer 忽略规则留在本地。原始市场归因的 ZIP、文件 SHA-256 清单与简要结论单独保存在 runtime_layer/reports/research_archives 目录内。
