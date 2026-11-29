"""What do the new entries add beyond the prior opportunity set? Compare the identical stock codes."""
import json
import re
import numpy as np
import pandas as pd

from shocks import HERE,OUT,BASE,STAGED,PERIODS,lifetime_cagr


def sample(d,stage):return d[d.quoted.gt(0) if stage=="lifetime" else d.ready.eq(1)]


def main():
    cohorts={};matrices={};oracle=[];trans=[];paired=[];cases=[];risk=[];payload={};exit_counts=[];select=["base","close_breakout","volume_gap100","volume_narrow"]
    for i,(stage,(_,end,y)) in enumerate(PERIODS.items()):
        entries=pd.read_parquet(OUT/f"{stage}.parquet",filters=[("mode","==",3)])
        matured=pd.read_parquet(OUT/f"spring_gap_{stage}.parquet",filters=[("mode","==",3)])
        leader=matured[matured.rule=="volume_gap100"].set_index("symbol")
        base=matured[matured.account=="base"].set_index("symbol").loc[leader.index]
        eligible=leader.quoted.gt(0) if stage=="lifetime" else leader.ready.eq(1)
        ids=leader.index[eligible];cohorts[stage]=set(ids)
        hold=pd.read_parquet(BASE/("lifetime_stocks.parquet" if stage=="lifetime" else f"{stage}.parquet"),
                             filters=[("mode","==",0),("rule","==","hold")]).set_index("symbol")
        for r in select:
            v=matured[matured.rule==r].set_index("symbol").loc[ids];b=base.loc[ids]
            changed=(abs(v.nav-b.nav)>1e-9)|(abs(v.mdd-b.mdd)>1e-9)
            for label,view in [("all",v),("main_SH",v[v.index.str.endswith(".SH")&~v.index.str.startswith("68")]),
                               ("main_SZ",v[v.index.str.endswith(".SZ")&~v.index.str.startswith("30")]),
                               ("ChiNext",v[v.index.str.startswith("30")]),("STAR",v[v.index.str.startswith("68")])]:
                if not len(view):continue
                g=lifetime_cagr(view.nav,view.anchor,end) if stage=="lifetime" else view.nav**(1/y)-1 if y else None
                risk.append(dict(period=stage,rule=r,group=label,n=len(view),positive=(view.nav>1+1e-10).sum(),median=view.nav.median()-1,
                         cagr=g.median() if g is not None else None,mdd=view.mdd.median(),above20=int((g>.2).sum()) if g is not None else None,
                         dd15=int((view.mdd<=.15).sum()),joint=int(((g>.2)&(view.mdd<=.15)).sum()) if g is not None else None,
                         early_sales=view.added.sum(),exited_names=(view.added>0).sum(),changed=changed.loc[view.index].sum(),worst=view.nav.min()-1))
            higher=v.nav>b.nav+1e-9;lower=v.mdd<b.mdd-1e-9
            paired.append(dict(period=stage,rule=r,n=len(ids),higher=higher.sum(),lower_dd=lower.sum(),both=(higher&lower).sum(),
                              lower_return=(v.nav<b.nav-1e-9).sum(),unchanged=(~changed).sum(),weight=v.weight.mean()))
        for code,row in leader[leader.quoted>0].iterrows():
            line=[int(row.ready),None if pd.isna(row.anchor) else row.anchor]
            payload.setdefault(code,{})[i]=line
        for r in ["volume_gap100","close_breakout","close_volume","base"]:
            z=matured[matured.rule==r]
            for row in z[z.quoted>0].itertuples():
                payload[row.symbol][i].extend([round(row.nav-1,7),round(row.mdd,7)])
        if stage=="main":
            z=leader.loc[ids]
            for name in dict.fromkeys(["002290.SZ","688599.SH",z.nav.idxmin(),z[z.quoted==z.quoted.max()].nav.idxmin()]):
                cases.append(dict(symbol=name,quoted=z.at[name,"quoted"],net=z.at[name,"nav"]-1,dd=z.at[name,"mdd"],early_sales=z.at[name,"added"],
                                  base=base.at[name,"nav"]-1,base_dd=base.at[name,"mdd"],buy_hold_fractional=hold.at[name,"nav"]-1))
        if not y and stage!="lifetime":continue
        previous={};after={};enter={};before_names=["","weighted_","guard_","freq_","cls_","spring_"]
        def passed(z):
            z=z.set_index("symbol").loc[ids]
            g=lifetime_cagr(z.nav,z.anchor,end) if stage=="lifetime" else z.nav**(1/y)-1
            return (g.gt(.2)&z.mdd.le(.15)).to_numpy()
        for pre in before_names:
            d=pd.read_parquet(STAGED/f"{pre}{stage}.parquet",filters=[("mode","==",3)],columns=["symbol","mode","rule","nav","mdd","anchor"])
            for key,z in d.groupby("rule"):previous["earlier/"+pre+key]=passed(z)
        # Exclude the optimistic touch and hindsight-high execution assumptions.
        for family in ("","anchor_","intra_","regular_","regular_follow_","regular_gap_","spring_","spring_follow_","spring_gap_"):
            d=pd.read_parquet(OUT/f"{family}{stage}.parquet",filters=[("mode","==",3)])
            for (rule,acct),z in d.groupby(["rule","account"]):
                if rule in ("sell10_touch","high_mark") or rule=="base":continue
                key=family+rule+"/"+acct
                after[key]=passed(z)
                if family in ("","anchor_","intra_"):enter[key]=after[key]
        mat=pd.DataFrame({**previous,**after},index=ids);matrices[stage]=mat
        former=np.logical_or.reduce(list(previous.values()));buy=np.logical_or.reduce(list(enter.values()));now=mat.any(axis=1).to_numpy()
        without_intraday=mat.loc[:,[c for c in mat if not c.startswith("intra_")]].any(axis=1).to_numpy()
        scores=mat.sum()
        oracle.append(dict(period=stage,n=len(ids),prior_labels=len(previous),new_labels=len(after),best_single=int(scores.max()),
                           best_label=scores.idxmax(),prior_oracle=former.sum(),including_new_entry_oracle=(former|buy).sum(),
                           all_oracle=now.sum(),without_intraday_proxy=without_intraday.sum(),increase=int(np.sum(now&~former))))
        # Fixed original entry list only, optimistic perfect selection and T+1 exits.
        log=pd.read_parquet(OUT/f"fills_{stage}.parquet")
        for key in ["volume5","breakout","limit_proxy","volume20"]:
            e=log[log.rule==key]
            upper=np.log1p(e.best.clip(lower=0)).groupby(e.symbol).sum().reindex(ids,fill_value=0)
            yrs=y if y else (pd.Timestamp(end)-pd.to_datetime(leader.loc[ids].anchor)).dt.days/365.2425
            if not y:yrs=yrs.where(yrs>=1)
            target=np.log(1.2)*yrs
            actual=entries[(entries.rule==key)&(entries.account=="alone")].set_index("symbol").loc[ids].nav
            assert (upper+1e-9>=np.log(np.maximum(1e-100,actual))).all()
            exit_counts.append(dict(period=stage,rule=key,n=len(ids),median_optimistic_cagr=np.expm1(upper/yrs).median(),
                                    optimistic_above20=int((upper>target).sum()),actual_above20=int((np.log(np.maximum(actual,1e-100))>target).sum())))
    for tags in [("early","main"),("old","early","main"),("reserved","old","early","main")]:
        common=sorted(set.intersection(*[cohorts[k] for k in tags]));columns=matrices[tags[0]].columns
        m=[matrices[k].loc[common,columns] for k in tags]
        all_labels=np.logical_and.reduce([v.to_numpy() for v in m]);any_label=np.logical_and.reduce([v.any(axis=1).to_numpy() for v in m])
        trans.append(dict(periods="/".join(tags),n=len(common),gap_rule_every=int(np.logical_and.reduce([v["spring_gap_volume_gap100/exit"].to_numpy() for v in m]).sum()),
                          hindsight_same_per_stock=all_labels.any(1).sum(),hindsight_per_stock_and_period=any_label.sum()))
    for file,rows in [("periods",risk),("paired",paired),("case_accounts",cases),("policy_bound",oracle),("cross_period",trans),("exit_bound",exit_counts)]:
        pd.DataFrame(rows).to_csv(HERE/f"{file}.csv",index=False,encoding="utf-8-sig")
    template=(HERE.parent/"single_stock_overlay/stock_review.html").read_text(encoding="utf-8")
    header="<thead><tr>"+"".join(f"<th>{x}</th>" for x in ["区间","放量高收后高开 1% 卖","放量突破次开卖","放量高收次开卖","原候选","起点"])+"</tr></thead>"
    template,n=re.subn(r"<thead>.*?</thead>",header,template,count=1);assert n==1
    note="四列均为十万元单股账户，含整手、最低佣金、一字板与停报压力。基础策略为重复冲击且近期偏弱时减仓，并检查春节复市第三日；新卖点只在原先已持有该股时生效。公司换股回收另见研究报告。"
    template,n=re.subn(r"<p>原版各用.*?</p>",f"<p>{note}</p>",template,count=1);assert n==1
    assert len(payload)==5563
    (OUT/"stock_lookup.html").write_text(template.replace("单股回测对照","放量冲高后的逐股买卖对照").replace("__ACCOUNTS__",json.dumps(payload,separators=(",",":"))),encoding="utf-8")
    print(pd.DataFrame(oracle).to_string(index=False))


if __name__=="__main__":main()
