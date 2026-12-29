"""Does an instruction chosen the prior evening benefit from switching to the next close?"""
from guard_accounts import *
from guard_features import get_features
from discovery import filters


def auction_rules(f):
    positive=f.r5>.05+1.e-10
    return {
       "any":f.s>=0,
       "hot_wick":positive&(f.clv<=.55),
       "hot_lower":positive&(f.clv<=.5),
       "high_vol":(f.vol>=3)&(f.clv<.5),
       "large_wick":(f.upper>=.6)&positive,
       "wick":(f.upper>=.5),
       "weak_close":f.clv<=.5,
       "break_weak":f.new60&(f.clv<=.8),
       "break_high":f.new60&f.highday,
       "fresh":f.firstlock,"lock":f.lock,"fast":positive&f.highday,
       "diverge":(f.clv<=.5)&(positive|(f.vol>=3)),
       "runaway":positive&(f.vol>=3)&(f.clv<=.5),"hot25":positive&(f.clv<=.25),
       "hot75":positive&(f.clv<=.75),
       "wk30":(f.r5>.03)&(f.clv<=.5),"wk10":(f.r5>.10)&(f.clv<=.5),
       "vr2":(f.vol>=2)&(f.clv<=.5),"vr4":(f.vol>=4)&(f.clv<=.5),
    }


def compare(m,b,f):
    d=b.tape
    base=make(m,b,"base")
    orders,flag=closing_orders(m,b)
    rows=[];by_year=[]
    for k,g in auction_rules(f).items():
        item=make(m,b,k,orders,mask=g,action="close",close=flag)
        stats=paired_stats(d,base,item)
        a=item.chosen
        y=pd.Series(item.delta[a]).groupby(d.year[a].to_numpy()).mean()
        pct=pd.Series(item.delta[a]).groupby(d.signal[a].to_numpy()).mean()
        u=paired_stats(d,base,item,mask=g)
        uses=item.at_close
        lift=np.expm1(item.delta[a])
        rows.append(dict(name=k,all_count=a.sum(),roll=(a&~uses).sum(),by_day=pct.mean(),
            n_days=len(pct),mean_log=item.delta[a].mean(),med=np.median(lift),mean=lift.mean(),
            win=(lift>1.e-10).mean(),pos_years=(y>0.).sum(),worst_year=y.min(),selected_protection=u["protection"],
            selected_keep=u["keep10"],selected_pain=u["pain_reduction"],**stats))
        for yr,u in y.items():by_year.append(dict(rule=k,year=yr,avg_log=u,n=(a&(d.year==yr).to_numpy()).sum()))
    return pd.DataFrame(rows),pd.DataFrame(by_year)


if __name__=="__main__":
    with study_command(OUT):
        m=Market();b=reference(m);f=get_features(b);rows,y=compare(m,b,f)
        save(rows,"development/auction");save(y,"development/auction_year")
        print(rows[["name","all_count","roll","mean_log","win","pos_years","worst_year","pain_reduction",
                   "protection","keep10","selected_protection","selected_keep"]].round(4).to_string(index=False))
