"""Translate the joint resampling tests into opportunity-matched comparisons for the offline report."""
from pathlib import Path
import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parents[2]/"runtime_layer/reports/breadth_entries_20261127"
BLOCKS={60:5000,120:10000,240:5000}
STUDY={"full":"2011 年起","old":"1997—2010","recent":"最近四年"}
METHOD={"fixed":"固定原机会","self":"独立判断日期"}
FILTERS={
    "base":"原双超跌",
    "joint":"双超跌与近似冰点",
    "with_newlow":"双超跌与净新高率 ≤ −10%",
    "with_deep":"双超跌与净新高率 ≤ −20%",
    "triple":"双超跌、近似冰点与净新高率 ≤ −10%",
    "decline":"双超跌且至少 20% 个股跌幅 ≥5%",
    "sma":"双超跌且站上 MA20 不超过 20%",
    "close25":"双超跌且至少 25% 收于日内上半部",
    "run5":"连续 5 日双超跌",
}
COLUMNS={
    "interval":"样本区间","mode":"入场判断","title":"额外条件","block":"交易日块长","draws":"重抽次数",
    "total":"原窗口数","n":"该规则窗口数","win":"保留后个股盈利比例","cash":"保留窗口均收益",
    "normalized":"按原窗口数折算收益","delta":"折算后相差百分点","maxdd":"最大窗口收盘回撤",
    "p25":"重抽差值2.5分位_百分点","p975":"重抽差值97.5分位_百分点",
    "positive":"重抽中折算收益提高的比例",
}


def combine():
    actual=pd.read_csv(OUT/"overlay_full.csv")
    base=actual[actual.rule.eq("base")].set_index(["era","method"])[["n","cash"]].rename(
        columns={"n":"total","cash":"parent"})
    actual=actual[actual.rule.isin(FILTERS)].join(base,on=["era","method"],validate="many_to_one")
    # Empty event slots contribute zero. This is a static opportunity comparison,
    # not compounded profit or an account return. Recheck-mode counts can differ.
    actual["normalized"]=actual.cash.fillna(0)*actual.n/actual.total
    actual["delta"]=(actual.normalized-actual.parent)*100
    actual.loc[actual.rule.eq("base"),"delta"]=0.
    q=pd.read_csv(OUT/"overlay_resample.csv")
    q=q[q.metric.eq("total_normalized_delta")&q.rule.isin(FILTERS)].copy()
    assert len(q)==len(FILTERS)*len(METHOD)*len(STUDY)*len(BLOCKS)
    assert (q.draws==q.block.map(BLOCKS)).all()
    assert (q.low<=q.high).all() and (q.valid<=q.draws).all()
    q["p25"]=q.low*100
    q["p975"]=q.high*100
    z=q.merge(actual.rename(columns={"era":"period"}),on=["period","method","rule"],
              how="left",validate="many_to_one")
    assert z.total.notna().all() and z.delta.notna().all()
    z["interval"]=z.period.map(STUDY)
    z["mode"]=z.method.map(METHOD)
    z["title"]=z.rule.map(FILTERS)
    z["list_order"]=z.rule.map({k:i for i,k in enumerate(FILTERS)})
    z=z.sort_values(["period","method","block","list_order"])
    fixed=z[z.method.eq("fixed")]
    assert (fixed.n<=fixed.total).all()
    assert np.allclose(z.loc[z.rule.eq("base"),["delta","p25","p975"]],0.)
    assert np.allclose(fixed.loc[fixed.rule.ne("base")&fixed.n.gt(0),"normalized"],
                       fixed.loc[fixed.rule.ne("base")&fixed.n.gt(0),"cash"]*
                       fixed.loc[fixed.rule.ne("base")&fixed.n.gt(0),"n"]/
                       fixed.loc[fixed.rule.ne("base")&fixed.n.gt(0),"total"])
    return z[["period","method","rule",*COLUMNS]]


def summaries():
    frames=[pd.read_csv(OUT/(k+"baskets.csv")) for k in ("","past_")]
    d=pd.concat(frames,ignore_index=True)
    d=d[d.gate.eq("dual")&d.group.eq("discount_q")&d.period.isin(STUDY)].copy()
    r=pd.read_csv(OUT/"risk.csv")
    r=r[r.gate.eq("dual")&r.group.eq("discount_q")].copy()
    q=d.merge(r[["period","h","max_dd","min_path","breach15","sum_n","sum_filled","sum_marked"]],
              on=["period","h"],validate="one_to_one")
    assert len(q)==12
    assert (q.observed==q.sum_marked).all()
    q["interval"]=q.period.map(STUDY)
    q["pp"]=q.edge*100
    q["peer_pp"]=q.peeredge*100
    q["unfilled_count"]=q.sum_n-q.sum_filled
    q["unpriced_count"]=q.sum_filled-q.sum_marked
    fields=dict(interval="区间",h="交易日数",events="市场窗口",valid="可计价窗口",sum_n="入选记录",
        unfilled_count="未入场",unpriced_count="期末无价",observed="可计价记录",wins="个股胜率",daywins="同日随机胜率",
        ret="平均净收益",market="同日随机净收益",pp="收益差_百分点",peer_pp="相似股票收益差_百分点",
        hit="窗口盈利比例",beat="窗口胜过随机比例",carry="未成交记现金且缺报沿用末价的收益",
        worst="最差窗口末收益",max_dd="最大窗口收盘回撤",breach15="有记录窗口回撤超过15%比例")
    return q[list(fields)].rename(columns=fields)


def main():
    z=combine()
    z[list(COLUMNS)].rename(columns=COLUMNS).to_csv(OUT/"附加条件对比.csv",index=False,encoding="utf-8-sig")
    summaries().to_csv(OUT/"组合收益对照.csv",index=False,encoding="utf-8-sig")
    print("Coverage",len(z),"paired rows,",sum(BLOCKS.values()),"resampled paths")


if __name__=="__main__":main()
