"""Candidate definitions. All price filters apply at the original warning close."""
from guard_features import *
from guard_accounts import *
from auction import auction_rules
from discovery import filters
from confirmation import broad_orders

NAMES={
 "base":"原版次开卖出",
 "always1":"全部晚一个开盘",
 "always5":"全部晚五个开盘",
 "close_all":"全部换到收盘",
 "skip60":"突破 60 日高点就免卖",
 "skipfast":"急涨收最高就免卖",
 "skipquiet":"缩量近高就免卖",
 "quiet5":"缩量新高等五天",
 "light5":"缩量近高等五天",
 "market10":"普跌无封板等十天",
 "weak10":"普跌且已破均线等十天",
 "weaken":"普跌破均线就免卖",
 "close_weak":"近五日急涨后收弱，改收盘卖",
 "close_vol":"三倍量收弱，改收盘卖",
 "close_both":"急涨且三倍量收弱，改收盘卖",
 "close_wide":"急涨或三倍量收弱，改收盘卖",
 "close_wick":"急涨长上影，改收盘卖",
 "close_high":"突破收弱，改收盘卖",
 "severe":"九成跌破均线遇弱股提早恢复",
 "thaw":"大跌后的普涨日提前买回",
 "blend":"急涨收弱改收盘，普跌弱股等十天",
 "twin":"三倍量收弱改收盘，普跌弱股等十天",
 "quietblend":"组合加缩量新高",
 "tri":"急涨收弱改收盘，普跌和极端普跌保护",
 "storm":"三倍量收弱改收盘，极端普跌买回",
 "triple":"三倍量收弱改收盘，普跌与极端普跌",
}
AUCTION=dict(close_weak="hot_lower",close_vol="high_vol",close_wide="diverge",
             close_both="runaway",close_wick="large_wick",close_high="break_weak",close_all="any")
SPECIAL={"blend":("close_weak",True,False,False),"twin":("close_vol",True,False,False),
         "quietblend":("close_weak",True,True,False),"tri":("close_weak",True,False,True),
         "storm":("close_vol",False,False,True),"triple":("close_vol",True,False,True)}


def offers(m,b,f,keys,fee=FEE,slip=0,close_fails=None,variants=None):
    """One treatment per original sale. No switching after seeing a later price."""
    g=filters(f.assign(score=b.tape.score));a=auction_rules(f)
    if variants is not None:a.update(variants)
    d=b.tape
    original=d.sold.to_numpy();back=d.back.to_numpy()
    if any(x in AUCTION or x in SPECIAL for x in keys):
        close_order,allow=closing_orders(m,b,close_fails)
    lookup={}
    def delay(k):
        if k not in lookup:lookup[k]=defer(m,b,"fixed",k)
        return lookup[k]
    def early(key):
        if key not in lookup:lookup[key]=advance(m,b,key)
        return lookup[key]
    for name in keys:
        if name=="base":
            yield make(m,b,name,mask=np.zeros(len(d),bool),fee=fee)
        elif name in AUCTION:
            yield make(m,b,name,close_order,mask=a[AUCTION[name]],fee=fee,action="close",close=allow,slip=slip)
        elif name in ("skip60","skipfast","skipquiet","weaken"):
            mask=g[{"skip60":"new60","skipfast":"fast","skipquiet":"quiet_high","weaken":"stress_weak"}[name]]
            yield make(m,b,name,back,mask=mask,fee=fee,action="skip")
        elif name in ("always1","always5","quiet5","light5","weak10","market10"):
            mask=g[{"always1":"all","always5":"all","quiet5":"quiet_break","light5":"quiet_high",
                    "weak10":"stress_weak","market10":"stress_light"}[name]]
            count=1 if name=="always1" else 5 if name.endswith("5") else 10
            yield make(m,b,name,delay(count),mask=mask,fee=fee,action="late")
        elif name in ("thaw","severe"):
            day=early(name)
            yield make(m,b,name,back=day,mask=day<back,fee=fee,action="restore")
        elif name in SPECIAL:
            auction,panic,quiet,severe=SPECIAL[name]
            low=g["stress_weak"].to_numpy()&panic
            away=g["quiet_break"].to_numpy()&quiet&~low
            close=a[AUCTION[auction]].to_numpy()&~low&~away
            order=original.copy()
            if panic:order[low]=delay(10)[low]
            if quiet:order[away]=delay(5)[away]
            order[close]=close_order[close]
            selected=close|away|low
            recovery=back.copy()
            if severe:
                ready=~selected&(early("severe")<back)
                recovery[ready]=early("severe")[ready]
                selected|=ready
            yield make(m,b,name,order,recovery,selected,fee,"mixed",close&allow,slip)
        else:raise ValueError(name)


def analysis(m,b,f,keys,fee=FEE,slip=0,trace=False,save_tape=False,boots=2000,**kw):
    anchors=None;reference_book=None
    summary=[];paired=[];matching=[];trades=[];curves=[];ledgers=[]
    if keys[0]!="base":raise ValueError("base first")
    for alt in offers(m,b,f,keys,fee,slip,**kw):
        current,curve=replay(m,b,alt,fee,trace=trace)
        if anchors is None:
            anchors=current
            reference_book=alt
            if b.period=="full" and not b.delay and not b.strict and fee==FEE:
                match_original(current)
        info=dict(period=b.period,rule=alt.name)
        u=paired_stats(b.tape,reference_book,alt)
        a=paired_stats(b.tape,reference_book,alt,mask=alt.chosen) if u["chosen"] else {}
        pos=~b.tape.initial.to_numpy();usable=pos&alt.chosen
        open_=pos&~b.tape.closed.to_numpy()
        late=alt.at_close
        row=dict(**info,**u,all_eligible=pos.sum(),all_selected=usable.sum(),pending=open_.sum(),
            pending_selected=(usable&open_).sum(),open_gain=alt.delta[open_].sum(),all_gain=alt.delta[pos].sum(),
            selected_avg=alt.delta[usable].mean() if usable.any() else np.nan,
            subset_protect=a.get("protection"),subset_keep10=a.get("keep10"),subset_pain=a.get("pain_reduction"),
            executed_close=late.sum(),closed_via_roll=int((usable&~late&(alt.out<alt.back)).sum()) if alt.action=="close" else 0,
            withdrawn=int((usable&(alt.out>=alt.back)).sum()))
        paired.append(row)
        if alt.name!="base" and not b.period.isdigit():
            tests=gain_test(m,b,alt,f,boots=boots)
            for label,item in tests.items():
                if label!="trade" and alt.action=="mixed":continue
                matching.append(dict(**info,control=label,**item))
        for s in compare_accounts(anchors,current):
            summary.append(dict(**info,**s))
        if save_tape:
            trades.append(current)
            ledgers.append(pd.DataFrame(dict(t=b.tape.signal,s=b.tape.s,policy=alt.name,chosen=alt.chosen,
                        out=alt.out,close=alt.at_close,back=alt.back,change=alt.change,delta=alt.delta,
                        share_log=alt.log)))
        if trace:curves.append(curve.assign(period=b.period))
    return dict(summary=pd.DataFrame(summary),paired=pd.DataFrame(paired),matching=pd.DataFrame(matching),
        trades=pd.concat(trades,ignore_index=True) if trades else pd.DataFrame(),
        curves=pd.concat(curves,ignore_index=True) if curves else pd.DataFrame(),
        ledgers=pd.concat(ledgers,ignore_index=True) if ledgers else pd.DataFrame())


def persist(items,tag):
    folder=OUT/tag;folder.mkdir(exist_ok=True,parents=True)
    for k,a in items.items():
        if a.empty:continue
        if k in ("trades","ledgers","curves"):
            a.to_parquet(folder/(k+".parquet"),index=False)
        else:save(a,tag+"/"+k)


def inspect_dev():
    m=Market();b=reference(m);f=get_features(b)
    a=analysis(m,b,f,list(NAMES),boots=700)
    persist(a,"development")
    res=a['summary'].query("group=='initial'").merge(a["paired"],on=['period','rule'])
    print(res[["rule","annual","annual_gap","dd","beat","lose","pain_reduction","protection","keep10"]].round(5).to_string(index=False))


if __name__=="__main__":
    with study_command(OUT):inspect_dev()
