"""Paired outcomes, loss tails, clustered uncertainty and a local per-stock lookup."""
import json
import re
import numpy as np
import pandas as pd
from market_recovery import HERE,OUT,BASE,PERIODS,lifetime_cagr


def board(name):
    if name.startswith(("300","301","302")):return "创业板"
    if name.startswith(("688","689")):return "科创板"
    return "沪市主板" if name.endswith(".SH") else "深市主板"


def main():
    counts=[];cross=[];examples=[];pairs=[];eligible_names={};good={};profit={};lookup={};tail=[]
    for n,(stage,(_,end,y)) in enumerate(PERIODS.items()):
        full=pd.read_parquet(OUT/f"final_{stage}.parquet")
        wide=pd.read_parquet(OUT/f"depth_{stage}.parquet",filters=[("rule","==","wide"),("account","==","plus100")])
        buyhold=pd.read_parquet(BASE/("lifetime_stocks.parquet" if stage=="lifetime" else stage+".parquet"),
                        filters=[("rule","==","hold"),("mode","==",0)]).set_index("symbol")
        for mode in (0,3):
            def get(key,acct="plus100"):
                return full[(full["mode"]==mode)&full.rule.eq(key)&full.account.eq(acct)].set_index("symbol")
            leader=get("confirm_filtered");base=get("base_filtered");plain=get("longstop");safer=wide[wide["mode"]==mode].set_index("symbol")
            mask=leader.quoted.gt(0) if stage=="lifetime" else leader.ready.eq(1)
            a=leader[mask];b=base.loc[a.index]
            if mode==3:
                eligible_names[stage]=set(a.index)
                for key,z in [("confirm_filtered",a),("base_filtered",b)]:
                    ann=lifetime_cagr(z.nav,z.anchor,end) if stage=="lifetime" else z.nav**(1/y)-1 if y else None
                    profit[(stage,key)]=set(z.index[z.nav.gt(1+1e-10)])
                    if ann is not None:good[(stage,key)]=set(z.index[ann.gt(.20)&z.mdd.le(.15)])
                labels=a.index.map(board)
                for label,group in [("all",a),*[(name,a[labels==name]) for name in sorted(set(labels))]]:
                    ann=lifetime_cagr(group.nav,group.anchor,end) if stage=="lifetime" else group.nav**(1/y)-1 if y else None
                    counts.append(dict(period=stage,board=label,n=len(group),positive=group.nav.gt(1+1e-10).sum(),
                             median=group.nav.median()-1,cagr=ann.median() if ann is not None else None,dd=group.mdd.median(),
                             growth20=ann.gt(.20).sum() if ann is not None else None,dd15=group.mdd.le(.15).sum(),
                             joint=(ann.gt(.20)&group.mdd.le(.15)).sum() if ann is not None else None,
                             worst=group.nav.min()-1,buys=group.buys.median(),new_buys=group.new_buys.median(),weight=group.weight.mean()))
                for name,row in leader[leader.quoted>0].iterrows():
                    values=[int(row.ready),None if pd.isna(row.anchor) else row.anchor]
                    for z in [leader,base,safer,plain]:
                        values.extend([round(float(z.at[name,"nav"])-1,7),round(float(z.at[name,"mdd"]),7)])
                    lookup.setdefault(name,{})[n]=values
                if stage=="main":
                    for name in dict.fromkeys(["002290.SZ","688599.SH",a.nav.idxmin(),a[a.quoted==a.quoted.max()].nav.idxmin()]):
                        examples.append(dict(symbol=name,quoted=int(a.at[name,"quoted"]),new_buys=int(a.at[name,"new_buys"]),
                                             net=a.at[name,"nav"]-1,mdd=a.at[name,"mdd"],baseline=b.at[name,"nav"]-1,
                                             old_dd=b.at[name,"mdd"],buy_hold_fractional=buyhold.at[name,"nav"]-1))
                    known=pd.read_csv(HERE/"transfer_sensitivity.csv").query("rule=='confirm_filtered'")
                    correction=a.nav.copy()
                    for r in known.itertuples():correction[r.old]=1+r.first_open_low
                    for label,nav in [("archive",a.nav),("three_known_first_open",correction)]:
                        tail.append(dict(policy=label,n=len(nav),median=nav.median()-1,positive=nav.gt(1+1e-10).sum(),loss50=nav.lt(.5).sum(),worst=nav.min()-1))
            against=[("baseline",b)]
            if mode==0:against.append(("hold",buyhold.loc[a.index]))
            for name,c in against:
                higher=a.nav.gt(c.nav+1e-10);lower=a.mdd.lt(c.mdd-1e-10)
                pairs.append(dict(period=stage,mode=mode,reference=name,n=len(a),higher=int(higher.sum()),lower_dd=int(lower.sum()),
                                  both=int((higher&lower).sum()),saved=int((a.nav.gt(1+1e-10)&c.nav.lt(1-1e-10)).sum()),
                                  lost=int((a.nav.lt(1-1e-10)&c.nav.gt(1+1e-10)).sum())))
    for tags in (("early","main"),("old","early","main"),("reserved","old","early","main"),("reserved","old","early","main","extension")):
        names=set.intersection(*[eligible_names[x] for x in tags])
        for key in ("base_filtered","confirm_filtered"):
            cross.append(dict(periods="/".join(tags),rule=key,n=len(names),every_positive=len(set.intersection(names,*[profit[(x,key)] for x in tags])),
                every_joint=len(set.intersection(names,*[good[(x,key)] for x in tags])) if "extension" not in tags else None))
    annual=[]
    for yr in range(1997,2027):
        d=pd.read_parquet(OUT/f"final_lot_{yr}.parquet",filters=[("account","==","plus100"),("ready","==",1)])
        b=d[d.rule=="base_filtered"].set_index("symbol");l=d[d.rule=="confirm_filtered"].set_index("symbol").loc[b.index]
        annual.append(dict(year=yr,n=len(l),new_return=l.nav.median()-1,base_return=b.nav.median()-1,
            paired_median=(l.nav-b.nav).median(),paired_mean=(l.nav-b.nav).mean(),new_dd=l.mdd.median(),base_dd=b.mdd.median(),
            paired_drawdown=(l.mdd-b.mdd).median(),changed=(abs(l.nav-b.nav)>1e-9).sum()))
    years=pd.DataFrame(annual)
    x=years[years.year<2026].paired_median.to_numpy()
    rng=np.random.default_rng(78491);starts=rng.integers(len(x),size=(10000,(len(x)+2)//3))
    samples=x[(starts[:,:,None]+np.arange(3))%len(x)].reshape(len(starts),-1)[:,:len(x)].mean(1)
    clusters=[dict(years=len(x),higher=(x>1e-9).sum(),equal=(abs(x)<=1e-9).sum(),lower=(x< -1e-9).sum(),
                  mean=x.mean(),median=np.median(x),p025=np.quantile(samples,.025),p975=np.quantile(samples,.975))]
    for name,rows in [("risk_summary",counts),("common_names",cross),("examples",examples),("paired",pairs),
                      ("annual_paired",annual),("year_blocks",clusters),("successor_check",tail)]:
        pd.DataFrame(rows).to_csv(HERE/f"{name}.csv",index=False,encoding="utf-8-sig")
    assert len(lookup)==5563
    template=(HERE.parent/"single_stock_overlay/stock_review.html").read_text(encoding="utf-8")
    head="<thead><tr>"+"".join(f"<th>{text}</th>" for text in ["时期","四十根＋市场退出＋低价过滤","同过滤原基准","二十根＋12% 止盈","四十根仅 8% 止损","起点"])+"</tr></thead>"
    template,n=re.subn(r"<thead>.*?</thead>",head,template,count=1);assert n==1
    template,n=re.subn(r"<p>原版各用.*?</p>","<p>各账户十万元起步，现金零息。按原价下整手、单边 0.10% 并设最低 5 元，含一字板和长期停报压力。每只股只交易自己。后继证券现金回收另作敏感性核对，表内沿用旧代码口径。</p>",template,count=1);assert n==1
    template=template.replace("单股回测对照","市场深跌回收的单股回测")
    (OUT/"stock_lookup.html").write_text(template.replace("__ACCOUNTS__",json.dumps(lookup,separators=(",",":"))),encoding="utf-8")


if __name__=="__main__":main()
