"""Cross-period feasibility, same-name comparisons, household-sized account examples and an offline lookup."""
import hashlib
import json
import re
import numpy as np
import pandas as pd
from study_stage import HERE,OUT,BASE,PERIODS,lifetime_cagr

FAMILIES=("", "weighted_","guard_","freq_","cls_","spring_")
LABELS=("full","cluster126","loss_condition","l_exit")


def main():
    joint={};rights={};eligible={};cross=[];bounds=[];pairs=[];examples=[];main_rows=[];lookup={};corporate=[]
    for n,(tag,(_,end,y)) in enumerate(PERIODS.items()):
        choices={};navs={};ready=None
        for prefix in FAMILIES:
            d=pd.read_parquet(OUT/f"{prefix}{tag}.parquet",filters=[("mode","==",3)],columns=["symbol","rule","ready","quoted","anchor","nav","mdd","buys","mode"])
            for rule,v in d.groupby("rule",sort=False):
                g=v[v.quoted.gt(0) if tag=="lifetime" else v.ready.eq(1)].set_index("symbol").sort_index()
                if ready is None:ready=g.index
                assert ready.equals(g.index)
                ann=lifetime_cagr(g.nav,g.anchor,end) if tag=="lifetime" else g.nav**(1/y)-1 if y else None
                key=prefix+rule
                if ann is not None:
                    choices[key]=(ann.gt(.20)&g.mdd.le(.15)).to_numpy()
                    navs[key]=hashlib.sha256(np.round(g[["nav","mdd"]].to_numpy(),9).tobytes()).hexdigest()
        eligible[tag]=set(ready)
        if choices:
            mat=pd.DataFrame(choices,index=ready);joint[tag]=mat
            best=mat.sum().sort_values(ascending=False)
            bounds.append(dict(period=tag,n=len(mat),tested=len(mat.columns),distinct_paths=len(set(navs.values())),
                               best_label=best.index[0],best_single=best.iloc[0],any_with_hindsight=int(mat.any(axis=1).sum())))
        spring=pd.read_parquet(OUT/f"spring_{tag}.parquet",filters=[("rule","in",list(LABELS))])
        buyhold=pd.read_parquet(BASE/("lifetime_stocks.parquet" if tag=="lifetime" else tag+".parquet"),filters=[("rule","==","hold"),("mode","==",0)]).set_index("symbol")
        for mode in (0,3):
            frame=spring[spring["mode"]==mode]
            sets={k:frame[frame.rule==k].set_index("symbol") for k in LABELS}
            ref=sets["full"].loc[ready];rights[tag]={}
            for key,x in sets.items():
                z=x.loc[ready]
                ann=lifetime_cagr(z.nav,z.anchor,end) if tag=="lifetime" else z.nav**(1/y)-1 if y else None
                comparisons=[("prior",ref)]
                if mode==0:comparisons.append(("hold",buyhold.loc[ready]))
                for comp,g in comparisons:
                    more=z.nav.gt(g.nav+1e-10);less=z.mdd.lt(g.mdd-1e-10)
                    pairs.append(dict(period=tag,mode=mode,rule=key,comparison=comp,n=len(z),higher=more.sum(),lower_dd=less.sum(),both=(more&less).sum()))
                if mode==3:
                    rights[tag][key]=set(z.index[z.nav.gt(1+1e-10)])
                    main_rows.append(dict(period=tag,rule=key,n=len(z),positive=(z.nav>1+1e-10).sum(),no_entry=(z.buys==0).sum(),
                        median=z.nav.median()-1,cagr=ann.median() if ann is not None else None,mdd=z.mdd.median(),
                        annual20=(ann>.20).sum() if ann is not None else None,dd15=(z.mdd<=.15).sum(),
                        joint=((ann>.20)&(z.mdd<=.15)).sum() if ann is not None else None,buys=z.buys.median(),exposure=z.weight.mean(),worst=z.nav.min()-1))
            if mode==3:
                c=sets["l_exit"]
                for row in c[c.quoted>0].itertuples():
                    code=row.Index;values=[int(row.ready),None if pd.isna(row.anchor) else row.anchor]
                    for key in ("l_exit","loss_condition","cluster126","full"):
                        g=sets[key];values.extend([round(g.at[code,"nav"]-1,7),round(g.at[code,"mdd"],7)])
                    lookup.setdefault(code,{})[n]=values
                if tag=="main":
                    z=c.loc[ready]
                    for code in dict.fromkeys(["002290.SZ","688599.SH","601933.SH",z.nav.idxmin(),z[z.quoted==z.quoted.max()].nav.idxmin()]):
                        examples.append(dict(symbol=code,quoted=z.at[code,"quoted"],net=z.at[code,"nav"]-1,dd=z.at[code,"mdd"],buys=z.at[code,"buys"],
                                  original=ref.at[code,"nav"]-1,original_dd=ref.at[code,"mdd"],hold_fractional=buyhold.at[code,"nav"]-1))
                    ex=pd.read_csv(HERE/"transfer_sensitivity.csv")
                    for key in ex.rule.unique():
                        raw=sets[key].loc[ready].nav.copy();adj=raw.copy()
                        for trade in ex[ex.rule==key].itertuples():adj.at[trade.old]=1+trade.alternative_low
                        for label,v in [("archived",raw),("three_known_successors",adj)]:
                            corporate.append(dict(rule=key,case=label,n=len(v),median=v.median()-1,positive=v.gt(1+1e-10).sum(),
                                                   below_half=v.lt(.5).sum(),worst=v.min()-1,worst_stock=v.idxmin()))
    for tags in [("early","main"),("old","early","main"),("reserved","old","early","main"),("reserved","old","early","main","extension")]:
        names=sorted(set.intersection(*[eligible[t] for t in tags]))
        has_growth=all(t in joint for t in tags)
        for key in LABELS:
            wins=set.intersection(*[rights[t][key] for t in tags])
            both=sum(np.logical_and.reduce([joint[t].loc[names,"spring_"+key].to_numpy() for t in tags])) if has_growth else None
            cross.append(dict(periods="/".join(tags),rule=key,n=len(names),positive_all=len(wins.intersection(names)),joint_all=both))
        if has_growth:
            panels=[joint[t].loc[names,joint[tags[0]].columns].to_numpy() for t in tags]
            fixed=np.logical_and.reduce(panels).any(1);switch=np.logical_and.reduce([v.any(1) for v in panels])
            cross.extend([dict(periods="/".join(tags),rule=label,n=len(names),positive_all=None,joint_all=int(v.sum())) for label,v in
                               [("oracle_one_policy_per_stock",fixed),("oracle_policy_per_stock_and_period",switch)]])
    annual=[]
    for year in range(1997,2027):
        d=pd.read_parquet(OUT/f"spring_{year}.parquet",filters=[("ready","==",1),("rule","in",list(LABELS))])
        prior=d[d.rule=="full"].set_index("symbol")
        for key in LABELS[1:]:
            z=d[d.rule==key].set_index("symbol").loc[prior.index]
            annual.append(dict(year=year,rule=key,net=z.nav.median()-1,base=prior.nav.median()-1,dd=z.mdd.median(),old_dd=prior.mdd.median(),
                               paired=(z.nav-prior.nav).median(),higher=int((z.nav>prior.nav+1e-10).sum())))
    a=pd.DataFrame(annual);blocks=[];rng=np.random.default_rng(18607)
    for key,g in a[a.year<2026].groupby("rule"):
        x=g.paired.to_numpy();start=rng.integers(len(x),size=(10000,(len(x)+2)//3))
        boot=x[(start[:,:,None]+np.arange(3))%len(x)].reshape(len(start),-1)[:,:len(x)].mean(1)
        blocks.append(dict(rule=key,years=len(x),positive=(x>1e-9).sum(),negative=(x< -1e-9).sum(),mean=x.mean(),p025=np.quantile(boot,.025),p975=np.quantile(boot,.975)))
    for f,rows in [("coverage_bounds",bounds),("joint_windows",cross),("candidates",main_rows),("paired",pairs),("examples",examples),
                   ("successor_effect",corporate),("annual_pairs",annual),("year_blocks",blocks)]:
        pd.DataFrame(rows).to_csv(HERE/f"{f}.csv",index=False,encoding="utf-8-sig")
    template=(HERE.parent/"single_stock_overlay/stock_review.html").read_text(encoding="utf-8")
    header="<thead><tr>"+"".join(f"<th>{v}</th>" for v in ("区间","重复减仓＋春节第三日确认","重复且历史偏弱才减仓","仅按深跌次数减仓","原深跌全仓","评估起点"))+"</tr></thead>"
    template,n=re.subn(r"<thead>.*?</thead>",header,template,count=1);assert n==1
    template,n=re.subn(r"<p>原版各用.*?</p>","<p>四列都用十万元本金、整手、每边 0.10% 和最低 5 元，含一字板、停报压力与原始 1 元过滤。第一列在春节复市第三个有量日收盘检查个股与市场，未同时走强则次开卖。换股回收另列在研究报告。</p>",template,count=1);assert n==1
    assert len(lookup)==5563
    (OUT/"stock_lookup.html").write_text(template.replace("单股回测对照","重复冲击与分批仓位的逐股对照").replace("__ACCOUNTS__",json.dumps(lookup,separators=(",",":"))),encoding="utf-8")
    print(pd.DataFrame(bounds).to_string(index=False))


if __name__=="__main__":main()
