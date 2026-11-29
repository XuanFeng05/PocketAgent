"""Render the established offline stock-lookup UI with the new allocation and stress results."""
import json
import re
import pandas as pd

from peer_data import HERE,OUT,PERIODS


def main():
    payload={}
    for idx,stage in enumerate(PERIODS):
        d=pd.read_parquet(OUT/f"price_{stage}.parquet",filters=[("rule","in",["unchanged","recent_exit"])])
        w=pd.read_parquet(OUT/f"size_{stage}.parquet",filters=[("rule","==","three_quarters"),("mode","==",3)]).set_index("symbol")
        def view(rule,mode):return d[(d.rule==rule)&(d["mode"]==mode)].set_index("symbol")
        base=view("unchanged",0);stress=view("unchanged",3);low=view("recent_exit",3)
        for row in base[base.quoted>0].itertuples():
            code=row.Index
            record=[int(row.ready),None if pd.isna(row.anchor) else row.anchor,round(row.nav-1,7),round(row.mdd,7)]
            for table in [stress,low,w]:record.extend([round(max(0,table.at[code,"nav"])-1,7),round(table.at[code,"mdd"],7)])
            payload.setdefault(code,{})[idx]=record
    template=(HERE.parent/"single_stock_overlay/stock_review.html").read_text(encoding="utf-8")
    header="<thead><tr>"+"".join("<th>"+s+"</th>" for s in ["区间","节日全仓／反弹半仓","同策略·整手压力","加 1 元过滤·整手压力","固定 75%·整手压力","评估起点"])+"</tr></thead>"
    template,n=re.subn(r"<thead>.*?</thead>",header,template,count=1);assert n==1
    note="节日买点投入全部可用资金，市场抛售后的买点投入一半。压力列按十万元本金、整手、最低费、一字板与长期停报减记计算。近 20 根原始收盘曾触及 1 元时，过滤版暂停买入；持有中跌至 1 元及以下则在可卖开盘退出。表内沿用旧代码估值。海通证券、中航机电和中航电测的换股或代码变更另见研究报告。"
    template,n=re.subn(r"<p>原版各用.*?</p>",f"<p>{note}</p>",template,count=1);assert n==1
    template=template.replace("单股回测对照","按买点分配仓位的逐股对照")
    assert len(payload)==5563 and template.count("__ACCOUNTS__")==1
    (OUT/"allocation_lookup.html").write_text(template.replace("__ACCOUNTS__",json.dumps(payload,separators=(",",":"))),encoding="utf-8")
    print(len(payload),"local stock accounts")


if __name__=="__main__":main()
