# 本地复现与盲选

在 PocketAgent 的 x64 Visual Studio Developer PowerShell 中，使用原项目环境和本地已验证的 `all_ashare_20261129` 输入进行完整研究。

```powershell
.venv/Scripts/python.exe plans/signal_ranking/reproduce.py
```

需要既有股价面板、原始开盘价、成交额、当季候选特征、每日指标信号、交易日历，以及先前有限资金研究的基准账户。编译使用 MSVC C++17，训练使用 NumPy，工作区无需安装机器学习框架。运行文件保存在 `runtime_layer/reports/all_ashare_20261129/signal_ranking`；本目录收录方法、代码与汇总，无需下载行情。

- `events.py` 构造机会和标签，`models.py` 用每年之前的已退出交易做主试验。2017 年至 2026 年从不同时点出发学习，2014–2016 年只用于预热。收益标签为一进一出的含费技术收益，单笔可以跨年。
- `followup.py` 执行另行登记的浅树、等待门槛和散列控制，`transfer.py` 将同一固定模型用于六类指标。排序分数相同按原低波动顺序处理。每个持仓都保留原模型的技术退出、缺报和特殊事件处理约定。
- `replay.cpp` 调用原研究的同一撮合器，只向下单逻辑交付重新排序或过滤的列表。`assess.py` 计算账户、成对交易和按月块抽样不确定性。`diagnosis.py` 写入归因和冻结评分系数。
- `verify.py` 检查原基准复现、成交和日终资金、截止日期与信号标签。`audit_learning.py` 独立求解系数、验证六项指标的成交结果。`result_hashes.json` 记录汇总输出哈希。

### 盲选案例

双击本地输出目录的 `blind_cases.html`。文件可离线运行；页面只加载当时可见的行情和候选代号，真实日期、股票代码和收益保存在独立本地答案文件中。无需登录。案例按年份与固定散列抽取，选取及候选顺序均不使用随后收益；题目相互独立，个人选择不会改变后续抽题。等待按零单笔收益计算，看不清跳过，比较时只用三方都有结果的同组案例。

完成任意数量后导出 JSON，评分示例为

```powershell
.venv/Scripts/python.exe plans/signal_ranking/blind.py --grade 'D:/path/to/pocketagent-blind-answers.json'
```

评分明细默认写入本地输出目录的 `human_scored.csv`。持仓容量和跨日再入场引起的收益路径差异需另做真实组合回放；练习统计的是统一规则下的成对独立单笔收益。页面的选中、翻页、保存、重载、导出与窄屏适配可使用 `check_blind.cjs` 在隔离浏览器里验证，需本机 Edge 与 Playwright。该检查用合成答案，不会修改使用者此前保存的判断。

### 表格

冻结的对照评分入口为 `paper_score.py`。它读取已经按信号收盘日筛好的合格候选 CSV，输出固定顺序和影子模型顺序到标准输出。所需字段为 `signal_date`、`symbol` 和 `forward_freeze.json` 中列出的七项特征，`quarter_rank` 取该股票在 20 股名单的原始名次除以 20。只接受冻结日之后的数据。该入口不下载行情，也不执行交易。

`account_results.csv` 和 `annual_results.csv` 中比例以小数存储，`total` 是区间累计收益，`cagr` 为年化，`mdd` 为收盘最大回撤。`early` 是独立连续账户在 2017–2021 年的初段，`main` 是从 2022 年重新起跑的四个完整年度，`extension` 延续主账户至 2026-11-27，`continuous` 给从 2017 年一直持有至末日的全程。`end_cash` 与 `fees_on_initial` 均按区段起点净值归一。`hash` 是改变同日候选顺序的确定性随机对照，`gate_hash` 及 `half_hash` 是改变参与机会的随机对照。两种含 `foresight` 或 `hindsight` 的情形使用了未来数据。其它方法以实际可用时间为界。`/plain` 表示取消每周一次上限的敏感性情景；`/weekly` 为原约束；`10_lots` 是按原始开盘价换算整手、最低费用及受限成交压力；`10_peak` 是替代的收盘高点回撤退出，排序本身仍按原成本止损的训练标签生成。
