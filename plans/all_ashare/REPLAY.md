# 在已有本地行情上复现

运行环境为 PocketAgent 项目的 Python 环境和支持 C++17 的编译器。输入是 2026 年 11 月 29 日归档时的本地沪深日线目录、交易日历、股本变迁归档，以及 target20、triple_dashboard 和原 100 股日线。研究用到的日期和规则在 [protocol.json](protocol.json)。公司行为读取器版本和 SHA-256 在 [reader_provenance.json](reader_provenance.json)；本地已验证的 pytdx 1.72 原版模块为输出目录中的 `gbbq_reader.py`。源代码和统计报告可以通过 Git 同步，行情和第三方读取器需由使用者自行提供。

在仓库根目录的 PowerShell 中依次运行以下命令。可将环境变量 `POCKETAGENT_STUDY_OUTPUT` 设为另一个研究目录，并将已核验的读取器置于其中，以保留上一轮输出。命令中的编译步骤需要 Visual Studio x64 Developer PowerShell。

```powershell
$code = 'plans/all_ashare'
$py = '.venv/Scripts/python.exe'
if (!$env:POCKETAGENT_STUDY_OUTPUT) {
    $env:POCKETAGENT_STUDY_OUTPUT = Join-Path (Get-Location) 'runtime_layer/reports/all_ashare_20261129'
}
$study = $env:POCKETAGENT_STUDY_OUTPUT
& $py "$code/decode_actions.py"
& $py "$code/prepare.py"
& $py "$code/monthly.py"
& $py "$code/wire.py"
cl /nologo /O2 /EHsc /std:c++17 "$code/events.cpp" "/Fo$study/events.obj" "/Fe$study/events.exe"
& "$study/events.exe" "$study/frozen100" 2022-01-01 2025-12-31 "$study/control"
& "$study/events.exe" "$study/all" 2014-01-01 2021-12-31 "$study/historical"
& "$study/events.exe" "$study/all" 2022-01-01 2026-11-27 "$study/primary"
& "$study/events.exe" "$study/all" 2022-01-01 2026-11-27 "$study/reverse" reverse
& $py "$code/validate.py"
& $py "$code/ledger_check.py"
& $py "$code/universe_check.py"
& $py "$code/rank_check.py"
& $py "$code/summarize.py"
```

分期表的 `total_return`、`cagr`、`mdd` 用小数表示，回撤取正数。`end_cash_from_unit` 是各段起点净值归一为 1 后的期末现金，`avg_exposure` 为日均股票仓位。2026 年按年内累计列示。`shared5` 为共用现金的五仓账户，`inception_equal` 为期初等额分配后分别运作的个股账户，`monthly` 为共用现金的月度组合。`*_single_summary.csv` 列出各次运行全时段所有股票的单笔信号统计，主运行延长至 2026 年 11 月，不可视作单独 2022–2025 年统计。

`mode=base` 使用有效报价与成交量，`mode=stress` 附加单边一字板与长期缺报价测试。`priority=reverse` 在 2022 年起的五仓账户中对调代码优先级。`*_fills.csv` 的数量与单笔平仓回报对应单边 10 个基点的费用。年度回撤从前一年末净值重新计算，完整区间回撤允许跨年。
