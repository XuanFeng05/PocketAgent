# 研究数据生命周期与恢复

工作台、受管命令行和已接入的批量研究脚本会在本次任务完成后自动整理文件。它们不需要定时任务或后台清理服务。原有数据不会因为升级而被集中清扫。

## 哪些文件会变化

| 文件用途 | 处理方式 |
|---|---|
| 本次通过临时文件接口创建并登记的编译目标文件或临时工作文件 | 整个研究正常结束、身份和路径复核通过后直接删除。仅限本次申请的专用临时文件，不经过回收站。 |
| 本轮新增或改写、至少 512 KiB 的 CSV、NPY、BIN 研究数据 | 在支持压缩的本机 NTFS 卷上尝试原地无损压缩。路径、格式和读取方式保持不变。 |
| 已完成回测的报告、源程序、可执行文件、索引、JSON 配置、压缩包 | 保留。明细 CSV 可能透明压缩，仍可直接用原程序读取。 |
| 原始行情、导入快照、正式训练特征、缓存、模型、检查点、运行记录及历史归档 | 保留。不把这些目录作为研究输出目录整理。 |
| 失败、取消、未收齐分片、只完成一部分或状态不明的研究 | 保留已有文件，供核查和恢复。不会因为同目录之后有人完成研究而追删旧临时文件。 |

本轮的临时文件放在 runtime_layer/tmp/research 下的独立目录。即使文件名以 .tmp 或 .obj 结尾，未明确登记也会保留。共享 runtime_layer/tmp 中旧的 .exe、脚本、日志和未知文件不会被批量清除。主要子进程用 Python 的 -B 参数直接避免写入额外的字节码缓存。

NTFS 使用 Windows 的[文件压缩机制](https://learn.microsoft.com/en-us/windows/win32/fileio/compression-state)。文件会继续显示原来的逻辑长度，在资源管理器中查看“占用空间”可以看到实际分配量。读取压缩文件会增加一些 CPU 开销。无法安全处理的文件会跳过，例如正在写入、只读、加密、重解析点、硬链接和已有压缩的文件。若系统不支持 NTFS 文件压缩，保留原文件，不另存一份压缩包。

对至少 64 MiB 的 NPY 和 BIN 文件，程序先在内存中抽取 20 段各 64 KiB 的内容，共 1.25 MiB。短字典压缩后估计节省不足约 10% 就保持原状，减少重写密集矩阵的时间。这个抽样是速度与空间之间的经验取舍，不能精确预测 NTFS 压缩率。样本不保存、不上传。

## 如何使用

在工作台启动策略研究、三重滤网或恢复实验时，按原来的操作即可。程序先保存研究终态，再执行维护。若有压缩，结果页可以看到文件数和节省空间。刷新历史记录可查看最终维护信息。

在仓库根目录执行下列命令，可以分别运行合成行情、批量参数实验和三重滤网。第三个命令依赖本机已有行情。

~~~powershell
.\.venv\Scripts\python.exe -B -m app_layer.cli.research backtest --demo --strategy sma_trend
.\.venv\Scripts\python.exe -B -m app_layer.cli.research run --config docs/examples/research-batch-demo.json
.\.venv\Scripts\python.exe -B -m app_layer.cli.research triple --config config/research/triple_screen_v1.json
~~~

| 子命令 | 工作流 |
|---|---|
| run、backtest、technical | 通用实验、单次回测、技术分析实验 |
| triple、annual、study、shards | 三重滤网单股及批量、年度验证、案例研究、分片回放 |
| resume | 恢复已有研究。仅整理新生成的结果目录，直接复用旧结果时不重复处理 |
| offline | 任务包和结果包使用原有校验机制。运行与聚合阶段核对最终 JSON 中的完成状态和成功任务数 |
| ict、trend、target20 | ICT、个人趋势策略与收益目标实验 |

在相应子命令后添加 --help 查看原有参数。旧版 research_layer 与 backtest_layer 的 Python 模块保留原样，旧命令仍可执行。直接运行那些底层模块不会调用新维护流程。这样既有实现指纹和离线包仍可校验。新实验推荐用上面的统一命令。

### 批量研究脚本

近期个股评分、市场择时、因子增量、EFI、转折点、多空信号、广度研究等原有主脚本已接入，按原命令运行。C++ 编译和批量回放使用各自的 reproduce.py；全市场旧手工编译流程改用 [run_events.py](../plans/all_ashare/REPLAY.md)。编译的 .obj 进入临时目录，后续需要的 .exe 仍在原位置。

对既有脚本，只登记接入点对应的工作目录。独立运行未接入的子步骤、手工调用编译器、项目外目录或训练任务不会触发全盘扫描。切勿为了让历史证据匹配新版入口而改写旧校验表。历史源码版本记录仍指向生成当时的版本。

## 查看维护记录

运行记录按行写在 runtime_layer/maintenance/research_storage.jsonl，不向有校验清单的结果树写入额外文件。命令行的原有 JSON 输出仍然可供程序解析。

~~~powershell
Get-Content -LiteralPath runtime_layer/maintenance/research_storage.jsonl -Tail 5 -Encoding UTF8 |
    ForEach-Object { $_ | ConvertFrom-Json } |
    Select-Object finished_at,output,mode,state,candidates,compressed,saved_bytes,low_gain,removed,removed_bytes,skipped
~~~

- saved_bytes 以文件实际分配空间的前后差额计算。removed_bytes 单独记录临时文件的逻辑长度，两者不混用。
- low_gain 计数指预计收益低、维持原状的数值文件。skipped 和 issues 给出其他跳过原因。同一报告树有重叠写入时，任务可以继续，维护阶段会放弃对共享目录的压缩。
- 新增的记录未必包含所有历史运行。直接复用、列表查询、关闭模式及项目外输出不会触发压缩。
- 如果进程被强制终止，可能来不及写维护记录。研究脚本和引擎原有的状态文件、恢复命令及校验规则仍然有效。

## 预览与关闭

默认值为 auto。preview 只预览维护候选，不删除或压缩文件，研究本身仍按原参数运行并生成结果。off 关闭维护操作。下面的示例只改变当前终端里本次运行的设置。

~~~powershell
$prior = $env:POCKETAGENT_RESEARCH_STORAGE
try {
    $env:POCKETAGENT_RESEARCH_STORAGE = 'preview'
    .\.venv\Scripts\python.exe -B -m app_layer.cli.research run --config docs/examples/research-batch-demo.json
} finally {
    $env:POCKETAGENT_RESEARCH_STORAGE = $prior
}
~~~

若需解除个别文件的压缩，在资源管理器的文件属性中打开“高级”，取消“压缩内容以便节省磁盘空间”。先为文件恢复原大小预留空间。

## 后续新增研究脚本

新建批量研究时，在最外层包住整个计算、检验和报告生成过程。工作目录应位于本项目 runtime_layer/reports 的独立子目录，或由工作台新建的 runtime_layer/research/runs 下的单个实验目录。子进程只处理计算，不再为同一目录重复注册维护。

~~~python
from pathlib import Path
from app_layer.research_storage import study_command

out = Path("runtime_layer/reports/new_study")
with study_command(out) as storage:
    out.mkdir(parents=True, exist_ok=True)
    # 必须把可恢复数据直接写到正式位置
    result = run_and_validate(out)
    if result["status"] != "completed":
        storage.incomplete()
~~~

如需可丢弃的编译中间文件，调用 storage.compiler_object(原有目标路径) 取得本次路径并传给编译器。Python 临时文件可在有效维护范围内调用 storage.temporary_file()，写入时保留返回文件的身份。库调用可以直接使用 StudyStorage 上下文。不要把输入、后续回测要读的价格矩阵、状态、日志或断点登记为临时文件。

在 Windows 上，程序核对创建时记录的卷和文件标识、链接数、属性以及路径。清理通过[同一已核验的句柄](https://learn.microsoft.com/en-us/windows/win32/api/fileapi/nf-fileapi-setfileinformationbyhandle)完成，目录或文件被替换时跳过。程序不更改系统或进程全局临时目录。
