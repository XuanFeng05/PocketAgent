# 把市场择时与个股选择分开

本目录只做本地历史研究，复用 [原有交易时钟](../factor_increment/README.md) 和 [有条件延长版信号](../turning_signals/README.md)。不联网获取行情、不训练模型、不改应用默认值、不下单。请先读 [事前约定](PROTOCOL.md)，然后再看 [资金账本](CASH.md)、[集中度诊断](CAPACITY.md)、[门槛敏感性](SENSITIVITY.md) 与 [同轮开仓间隔](PACING.md)。后续试验已经看到部分主结果，不能当成全新样本外验证。

## 在本机复核

在仓库根目录，使用项目原有虚拟环境、日线股数、价格指数、前复权收益面板和前面几轮已完成的成交记录。第一条从上述输入重建本轮归因，第二条独立检查已算好的数据并更新页面，第三条只刷新本地页面与中文明细。`--browser` 使用本地 Node、Playwright 与 Edge 离线核对交互及截图，未安装时可省略。

```powershell
.\.venv\Scripts\python.exe -B -X utf8 plans\market_attribution\run_timing.py --browser
.\.venv\Scripts\python.exe -B -X utf8 plans\market_attribution\run_timing.py --verify --browser
.\.venv\Scripts\python.exe -B -X utf8 plans\market_attribution\run_timing.py --render
.\.venv\Scripts\python.exe -B -X utf8 -m pytest -q -p no:cacheprovider plans\market_attribution\test_market_attribution.py
```

打开 `runtime_layer/reports/market_attribution_20261127/index.html`。顶部切换时期和权重，资金部分还能切换分配上限。行情复盘使用主复核期，点 K 线或选择交易日，观察当时可用条件和事后结果。数据截止本地归档最后交易日，不能据此判断实时市场。

## 三本账

1. 对每笔原交易找同日、同持有长度、同终点时刻的合格股票篮子。市场篮子等额入场，期间不按每天的价格重新等权。普通市场用同一年中全部可观察同长度区间。策略净收益等于普通市场、择时差和同日选股差三者之和。交易越密集的日期对逐笔结果影响越大。日期等权、行情段等权和统一持有期限分别复核。
2. 对每笔匹配其他股票。先排除当日同向信号，限定主板、创业板或科创板同类，再用此前波动、近 20 日均成交额代理、相对 EMA26 偏离、5 日和 20 日涨跌的当日市场百分位寻找最近 15 只。另列同组 5 只以上的粗匹配与平均距离不高于 10% 的严格匹配。流动性、风险及超跌特征本身也是选股逻辑的一部分，匹配后的剩余只衡量这些特征之外的差异。
3. 固定资金按批次独立复利。每批用策略当时实际投入的名义金额乘市场收益，累计为市场贡献，其余为选股差额。两者相加等于累计利润。单独复利的市场替代终值因后续投入路径不同，不能直接与策略年化相除。每份资金全部退出后才可以复用。空缺名额现金收益计零。小篮子不额外限额时，单只股票可占一整份。另测至少 5 个名额，即每只最多占本批金额的五分之一。

按开仓当晚已知的行情计算条件。双重超跌的两个分子分别是收盘低于 0.90 倍 EMA26、低于 EMA26 减 3 ATR 的股票。上涨占比改善是当天占比高于上一市场日，不需要突破 50%。冰点代理用本地大跌比例，未与外部情绪数据拼接。只控制开仓，不因市场条件消失强制清仓。卖出按原反向信号或期限先到处理。按交易日成组估计误差，正式择时检验只在预先列出的 28 项中进行 Holm 校正。

## 可核对的本地文件

| 文件 | 检查内容 |
|---|---|
| 逐笔多头归因.csv、多头开仓日.csv、逐日市场温度.csv | 个股、原始买点日和全体市场日 |
| summary.csv、controls.csv、layer_controls.csv、indices.csv | 权重、相似组、来源和本地指数 |
| waves.csv、leave_wave.csv、clock_shifts.csv、intervals.csv | 集中度、平移时间和不确定性 |
| 择时开关对照.csv、family28.csv、entry_table.csv | 开关和不同分组的日期与交易结果 |
| replay.csv、delay.csv | 固定退出时钟下的开仓变化与等待成本 |
| capital.csv、capacity.csv、funded_attribution.csv | 资金模型、单股上限和终值拆分 |
| sample5.csv、pace.csv、pace_random.csv、session_risk.csv | 有限选股、开仓节奏以及压力回撤 |
| verified.json、browser.json | 独立价格与账户重算、浏览器核对 |

CSV 比例均为小数。前复权、交易限制、退市档案和日线报价可能有缺口。指数仅供风险特征对照，未模拟交易产品、最低佣金、市场冲击与整手要求。模拟空头另列，未核验实际可借券源和保证金，不计入多头资金结果。
