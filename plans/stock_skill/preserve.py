"""Snapshot the completed market study without writing to its source directory."""
from pathlib import Path
import hashlib,json,zipfile,subprocess,os,sys
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
OLD=ROOT/"runtime_layer/reports/market_attribution_20261127"
ARCHIVE=OLD.parent/"research_archives"/"market_attribution_20261127_c2a635a"
COMMIT="c2a635a9cfa647dd8f72f93319b7466c91c57552"


def digest(stream):
    h=hashlib.sha256()
    while block:=stream.read(1<<20):h.update(block)
    return h.hexdigest()


def read(k):return pd.read_csv(OLD/f"{k}.csv",encoding="utf-8-sig")


def conclusion():
    s=read("summary").query("period=='test' and scope=='priced' and side==1 and weight=='trade'").iloc[0]
    a=read("layer_controls").query("period=='test' and scope=='all' and control=='near' and weight=='trade'").iloc[0]
    w=read("pace").query("period=='test' and cost==.001 and bound==5 and key=='weak80' and method=='gap4'").iloc[0]
    b=read("capacity").query("period=='test' and capacity==5 and slots==5").set_index("key")
    u=b.loc["always"];v=b.loc["weak80"]
    return f"""# 市场择时研究结论留档

行情截止 2026-11-27，复核从 2019 年开始。研究代码版本为 {COMMIT} 。原目录和研究输入保持原状。解压后打开 report/index.html，所有原始输出均在 report 下。files.json 列出每个文件的相对位置、字节数和 SHA-256。

- 当前有条件延长版共 {s.n:,} 笔多单，{s.dates} 个开仓日，按间隔超过 20 日划分为 {s.waves} 轮。每笔等权的净收益 {s.net:.2%}，同期全市场 {s.market:.2%}，市场占 {s.market_share:.1%}。普通日期收益 {s.normal:.2%}，择时差额 {s.timing*100:.2f} 个百分点，选股差额 {s.selection*100:.2f} 个百分点。
- 同板块、相似波动、流动性、EMA26 偏离和 5 日及 20 日涨跌的无提示股票匹配 {a.n:,} 笔。策略 {a.net:.2%} 对相似组 {a.ref:.2%}，差 {a.edge*100:.2f} 个百分点，单项区间 [{a.lo*100:.2f}, {a.hi*100:.2f}]。未确认进一步挑选个股的独立贡献。
- 五份资金、每批至少五个名额，原版年化 {u.annual:.2%}、收盘最大回撤 {u.mdd:.2%}。要求至少 80% 股票收在其 EMA26 下方为 {v.annual:.2%}、{v.mdd:.2%}。在此基础上同轮新开仓至少相隔四个市场日为 {w.annual:.2%}、{w.mdd:.2%}。未限制单股金额时，80% 开关的年化优势反转。
- 四日间隔为看过风险阶段后提出的探索。历史被多次研究，归因不是因果结论，回撤不受保证。未改变原有执行逻辑。后续应在同一交易日期、相同持有期限和相同选股名额下研究个股选择。
"""


def main():
    ARCHIVE.mkdir(parents=True,exist_ok=True)
    dst=ARCHIVE/"market_attribution_20261127.zip";tmp=ARCHIVE/"market_attribution_20261127.partial"
    if dst.exists():
        with zipfile.ZipFile(dst) as z:
            items=json.loads(z.read("files.json"))
            for f in items:
                with z.open(f["path"]) as fd:assert digest(fd)==f["sha256"]
        print("Existing archive verified",len(items));return
    paths=sorted(p for p in OLD.rglob("*") if p.is_file())
    assert paths and (OLD/"index.html").exists()
    contents=conclusion();items=[]
    with zipfile.ZipFile(tmp,"x",zipfile.ZIP_DEFLATED,compresslevel=1,allowZip64=True) as z:
        for p in paths:
            key="report/"+p.relative_to(OLD).as_posix()
            with p.open("rb") as fd:h=digest(fd)
            items.append(dict(path=key,bytes=p.stat().st_size,sha256=h))
            z.write(p,key)
        z.writestr("README.md",contents)
        z.writestr("files.json",json.dumps(items,ensure_ascii=False,indent=2))
        print("packed",len(items),flush=True)
    with zipfile.ZipFile(tmp) as z:
        for f in items:
            assert z.getinfo(f["path"]).file_size==f["bytes"]
            with z.open(f["path"]) as fd:assert digest(fd)==f["sha256"]
        assert z.read("README.md").decode()==contents
    tmp.rename(dst)
    (ARCHIVE/"结论.md").write_text(contents,encoding="utf-8-sig")
    with dst.open("rb") as fd:sha=digest(fd)
    (ARCHIVE/"archive.json").write_text(json.dumps(dict(commit=COMMIT,archive=dst.name,bytes=dst.stat().st_size,
                 sha256=sha,files=items),ensure_ascii=False,indent=2),encoding="utf-8")
    print(dst.name,len(items),dst.stat().st_size,sha)


if __name__=="__main__":main()
