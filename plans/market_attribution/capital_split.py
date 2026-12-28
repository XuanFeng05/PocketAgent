"""Reconcile the financed wealth gap using the same notional at each actual entry."""
from cash_clock import *


def scaled(frame,k):
    f=frame.sort_values("t").copy()
    f["capital"]=f.groupby("lane").stock.transform(lambda y:(1+y).cumprod().shift(1,fill_value=1.)/k)
    f["passive_capital"]=f.groupby("lane").market.transform(lambda y:(1+y).cumprod().shift(1,fill_value=1.)/k)
    f["contribution"]=f.stock*f.capital
    f["common"]=f.market*f.capital
    f["selection"]=f.contribution-f.common
    f["standalone"]=f.passive_capital*f.market
    return f


def decompose(a,b,gate,calendar):
    """Group by entry date before comparing invested amounts. Dates are not selected using profits."""
    g=a.merge(b,on=["t","date"],suffixes=("_old","_new"),how="outer")
    g["gate"]=gate[g.t.to_numpy()]
    raw=g.capital_old.notna();used=g.capital_new.notna()
    assert (g.gate|~used).all()
    g["status"]=np.select([raw&used,raw&~g.gate,raw&g.gate,~raw&used],
                         ["shared","veto","displaced","new"],default="error")
    assert not (g.status=="error").any()
    g["weight_gap"]=(g.capital_new-g.capital_old)*g.stock_old
    g["mix_gap"]=g.capital_new*(g.stock_new-g.stock_old)
    g["difference"]=g.contribution_new.fillna(0)-g.contribution_old.fillna(0)
    g["below"]=calendar.below.to_numpy()[g.t]
    g["advancing"]=calendar.inc.to_numpy()[g.t]
    g["b"]=calendar.b.to_numpy()[g.t]
    g["a"]=calendar.a.to_numpy()[g.t]
    g["year"]=g.date.str[:4]
    return g


def main():
    q=Study();f=read("market_daily");rules=definitions(f)
    d=read("funded_batches");baseline=read("capital")
    out=[];ledgers=[];rows=[]
    for (p,k),g in d.groupby(["period","slots"]):
        base=scaled(g[g.key=="always"],k)
        for key,part in g.groupby("key"):
            event=scaled(part,k)
            tag=dict(period=p,slots=k,key=key)
            r=baseline[(baseline.period==p)&(baseline.slots==k)&(baseline.key==key)&(baseline.cost==.001)].iloc[0]
            np.testing.assert_allclose(event.contribution.sum(),r.total,atol=1e-11)
            np.testing.assert_allclose(event.standalone.sum(),r.market_total,atol=1e-11)
            u=decompose(base,event,rules[key],f)
            assert abs(u.difference.sum()-(event.contribution.sum()-base.contribution.sum()))<1.e-11
            if k==5 and key in ("dual","weak80","streak","dual_up","drop"):
                ledgers.append(u.assign(strategy=key))
            bulk={}
            for zone in ("shared","veto","displaced","new"):
                mask=u.status==zone
                bulk[zone]=u.difference[mask].sum();bulk[zone+"_n"]=mask.sum()
                bulk[zone+"_stock"]=u.stock_old[mask].mean()
            assert abs(u.weight_gap.sum()+u.mix_gap.sum()-bulk["shared"])<1.e-12
            rows.append(dict(**tag,**bulk,total=u.difference.sum(),weight=u.weight_gap.sum(),composition=u.mix_gap.sum()))
            out.append(dict(**tag,stock=event.contribution.sum(),market=event.common.sum(),
                select=event.selection.sum(),share=event.common.sum()/event.contribution.sum(),
                market_independent=event.standalone.sum(),mean=event.stock.mean(),mkt_mean=event.market.mean(),
                wins=(event.stock>0).mean(),big=event.contribution.max(),worst=event.contribution.min()))
    a=pd.DataFrame(out);b=pd.DataFrame(rows)
    save(a,"funded_attribution");save(b,"capital_bridge")
    save(pd.concat(ledgers,ignore_index=True),"batch_comparison")
    print(a.query("period=='test' and key in ['always','weak80']").round(4).to_string(index=False))
    print(b.query("period=='test' and key=='weak80'").round(4).to_string(index=False))


if __name__=="__main__":main()
