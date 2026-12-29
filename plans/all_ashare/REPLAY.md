# 在已有本地行情上复现

运行环境为 PocketAgent 项目的 Python 环境和支持 C++17 的编译器。输入是 2026 年 11 月 29 日归档时的本地沪深日线目录、交易日历、股本变迁归档，以及 target20、triple_dashboard 和原 100 股日线。研究用到的日期和规则在 [protocol.json](protocol.json)。公司行为读取器版本和 SHA-256 在 [reader_provenance.json](reader_provenance.json)；本地已验证的 pytdx 1.72 原版模块为输出目录中的 `gbbq_reader.py`。源代码和统计报告可以通过 Git 同步，行情和第三方读取器需由使用者自行提供。

在仓库根目录的 PowerShell 中依次运行以下命令。可将环境变量 `POCKETAGENT_STUDY_OUTPUT` 设为另一个研究目录，并将已核验的读取器置于其中，以保留上一轮输出。命令中的编译步骤需要 Visual Studio x64 Developer PowerShell。

```powershell
$code = 'plans/all_ashare'
$py = '.venv/Scripts/python.exe'
if (!$env:POCKETAGENT_STUDY_OUTPUT) {
    $env:POCKETAGENT_STUDY_OUTPUT = Join-Path (Get-Location) 'runtime_layer/reports/all_ashare_20261129'
}
foreach ($step in 'decode_actions', 'prepare', 'monthly', 'wire', 'run_events',
                  'validate', 'ledger_check', 'universe_check', 'rank_check', 'summarize') {
    & $py -B "$code/$step.py"
    if ($LASTEXITCODE -ne 0) { throw "$step failed ($LASTEXITCODE)" }
}
```

[run_events.py](run_events.py) 在原输出目录生成 `events.exe`，依次运行 100 股对照、全市场历史期、主期及逆序对照。已有输入面板时可单独执行 `& $py -B "$code/run_events.py"`。它会重写这四组同名回放表，后续 `validate.py` 仍使用同一个可执行文件。

默认模式下，使用项目 `runtime_layer/reports` 内受支持的研究子目录时，编译目标文件放在本次专用临时目录。全部回放成功后自动清理本次临时文件，并尝试在 NTFS 上原位压缩本次新增或更新且符合条件的大表。失败时保留临时文件。既有 `.obj` 不会被追溯删除。项目范围外的自定义输出目录仍可运行，自动清理和压缩会跳过。

分期表的 `total_return`、`cagr`、`mdd` 用小数表示，回撤取正数。`end_cash_from_unit` 是各段起点净值归一为 1 后的期末现金，`avg_exposure` 为日均股票仓位。2026 年按年内累计列示。`shared5` 为共用现金的五仓账户，`inception_equal` 为期初等额分配后分别运作的个股账户，`monthly` 为共用现金的月度组合。`*_single_summary.csv` 列出各次运行全时段所有股票的单笔信号统计，主运行延长至 2026 年 11 月，不可视作单独 2022–2025 年统计。

`mode=base` 使用有效报价与成交量，`mode=stress` 附加单边一字板与长期缺报价测试。`priority=reverse` 在 2022 年起的五仓账户中对调代码优先级。`*_fills.csv` 的数量与单笔平仓回报对应单边 10 个基点的费用。年度回撤从前一年末净值重新计算，完整区间回撤允许跨年。

## 复用全市场面板的独立回放

在同一开发者终端按需选择一条命令。每条都会重新编译并重写对应子目录的回放文件。汇总和交叉验证仍按各研究的原顺序单独执行，部分汇总脚本会改写 `plans` 中已有的结果表。

| 命令 | 包含的步骤 | 回放后的步骤 |
| --- | --- | --- |
| `& $py -B "$code/run_events.py" weekly` | 编译回测器和时序检查程序，检查通过后运行两段时期的正序、逆序共四组两周确认 | 在 [all_ashare_extension](../all_ashare_extension/RESULTS.md) 运行 `weekly_summary.py` |
| `& $py -B "$code/run_events.py" stock_indicator_replay` | 运行 `ma60_audit.py`，编译 `replay.cpp` 并运行 `run.py` | 在 [stock_indicator_replay](../stock_indicator_replay/RESULTS.md) 依次运行 `summarize_run.py`、`validate.py` |
| `& $py -B "$code/run_events.py" triple_month_week` | 运行 `inputs.py`，编译 `replay.cpp` 并运行 `run.py` | 在 [triple_month_week](../triple_month_week/RESULTS.md) 依次运行 `summarize_run.py`、`validate.py`、`trade_profile.py` |
