"""Publish only to the local report directory. No HTTP endpoints or third-party scripts."""
from turns import *
from pairing import NAMES,PERIODS,load_sets,combined,bounds
from direction import isolated,forward
from landmarks import Frame

CASES=[
    ("300554.SZ","2024-05-22",43,32,"三超新材","平多、开空都取卖②"),
    ("300707.SZ","2022-08-02",89,63,"威唐工业","提前结束观察会错过卖⑤"),
    ("300766.SZ","2024-03-07",35,38,"每日互动","卖②的成交价反而更低"),
    ("300549.SZ","2024-03-12",38,43,"优德精密","价格接近，时间差一天"),
    ("002290.SZ","2024-02-07",31,36,"禾盛新材","局部低点在倒数第二条"),
    ("002230.SZ","2015-08-27",56,40,"科大讯飞","连续探低的历史片段")]


def records(df):
    return json.loads(df.to_json(orient="records",force_ascii=False,double_precision=9))


def look(q,idx):
    return q.days[idx]


def export_tables(q,sets):
    lo,hi=q.span("full")
    sset=sets["balanced"]
    z,d=combined(*(q.restrict(r,"full") for r in sset))
    i,j=bounds(z,d,q.T)
    group=np.repeat(np.arange(len(i)),j-i+1)
    s,t=divmod(z,q.T)
    name=q.stocks.name.fillna("").to_numpy()[s]
    base=np.where(np.isin(z,np.concatenate(sets["original"])),"原始",
                  np.where(np.isin(z,np.concatenate(sets["extra"])),"20日补报","延长观察"))
    nextday=t+1<hi
    entry=np.minimum(z+1,len(q.flat)-1)
    ok=nextday&((q.flat["flag"][entry]&np.where(d==1,BUY,SELL))!=0)
    precio=np.where(ok,q.flat["op"][entry],np.nan)
    confirmed=np.r_[z[i[1:]]//q.T==z[i[:-1]]//q.T,False]
    rank=np.arange(len(z))-i[group]+1
    end=z[j[group]]==z
    next_opp=np.minimum(j[group]+1,len(z)-1)
    details=pd.DataFrame({"证券":q.stocks.symbol.to_numpy()[s],"名称":name,"信号日":q.days[t],
           "方向":np.where(d>0,"买","卖"),"起因":base,"同向串编号":group+1,"序号":rank,
           "同向数量":j[group]-i[group]+1,"是否末条":end,"该串已结束":confirmed[group],
           "下一反向日":np.where(confirmed[group],q.days[z[next_opp]%q.T],""),
           "次开日期":np.where(nextday,q.days[np.minimum(t+1,hi-1)],""),
           "可模拟成交":ok,"前复权开盘":precio,"相对EMA26":q.f["d"][s,t],
           "市场折价超10%占比":q.tape.cal.b.to_numpy()[t],"市场下偏3ATR占比":q.tape.cal.a.to_numpy()[t]})
    details["命中局部转折"]=pd.Series(pd.NA,index=details.index,dtype="boolean")
    details["对应转折"]="";details["转折价格"]=np.nan;details["成交与转折相隔交易日"]=np.nan
    barrier=isolated(q)
    for side in [1,-1]:
        ix=d==side
        f=Frame(q,"full",side)
        at=ix&(t>=f.left)&(t<f.right)
        labels=f.match(z[at]);hit=labels>=0
        details.loc[at,"命中局部转折"]=hit
        pos=np.flatnonzero(at)[hit]
        turns=f.piv[labels[hit]]
        details.loc[pos,"对应转折"]=q.days[turns%q.T]
        details.loc[pos,"转折价格"]=q.flat["op"][turns]
        details.loc[pos,"成交与转折相隔交易日"]=z[pos]+1-turns
        for n in [5,10,20,60]:
            v,_=forward(q,barrier,z[ix],side,n)
            at=np.searchsorted(z,v.z.to_numpy())
            details.loc[at,f"第{n}日收盘涨跌幅"]=v.gross.to_numpy()
            details.loc[at,f"第{n}日方向净收益"]=v.net.to_numpy()
    save(details,"全部提示与反向节点")
    p=pd.read_parquet(OUT/"pairs.parquet",filters=[("period","==","full"),("kind","==","last"),("rule","==","balanced")])
    assert np.array_equal(q.days[p.signal],details["信号日"].to_numpy()[j[p.group_a]])
    assert np.array_equal(q.days[p.reverse],details["信号日"].to_numpy()[j[p.group_b]])
    table=pd.DataFrame({"证券":q.stocks.symbol.to_numpy()[p.s],"名称":q.stocks.name.to_numpy()[p.s],
           "方向":np.where(p.side==1,"多","模拟空"),"起串编号":p.group_a+1,"止串编号":p.group_b+1,
           "起串条数":p.na,"止串条数":p.nb,"开仓提示":q.days[p.signal],"平仓提示":q.days[p.reverse],
           "开仓次日":q.days[p.entry],"平仓次日":np.where(p.exit<hi,q.days[np.minimum(p.exit,hi-1)],""),
           "开仓价":p.entry_price,"平仓价":p.exit_price,"间隔交易日":p.days,"净收益":p.net,
           "两端可计价且无隔离":p.ok,"右端已由下个反向确认":p.confirmed,"确认等待":p.lag.replace(-1,np.nan),
           "含复权隔离":p.isolated})
    save(table,"两端末次配对")
    exemplars=[]
    for symbol,date,left,right,title,note in CASES:
        s=int(q.stocks.s[q.stocks.symbol==symbol].iloc[0])
        grp=int(details.loc[(details.证券==symbol)&(details.信号日==date),"同向串编号"].iloc[0])
        exemplars.append(dict(s=s,date=date,pre=left,post=right,name=title,caption=note))
        select=(details.证券==symbol)&(details.同向串编号.between(grp-1,grp+1))
        if symbol=="300554.SZ":
            check=details[select]
            assert list(check.方向)==["买","卖","卖","买"]
            assert list(check.是否末条)==[True,False,True,True]
            assert check.前复权开盘.iloc[2]>check.前复权开盘.iloc[1]
            pair=table[(table.证券==symbol)&((table.起串编号==grp)|(table.止串编号==grp))]
            assert len(pair)==2 and pair.iloc[0].平仓价==pair.iloc[1].开仓价==check.前复权开盘.iloc[2]
    return exemplars


def assemble():
    q=Study();sets=load_sets(True,True,True)
    book=read("book")
    if "--view-only" in sys.argv:
        cases=obj("case_config")
    else:
        cases=export_tables(q,sets)
        doc("case_config",cases)
    library=book[["symbol","name","days","buys","sells","last"]].fillna("").values.tolist()
    payload=dict(names=NAMES,periods=PNAMES,days=q.days.tolist(),start=q.span("full")[0],
          calendar=q.tape.cal[["b","a"]].round(6).values.tolist(),examples=cases,stocks=library,**obj("builtins"))
    tables=dict(timing="timing",matched="matched",waves="waves",episodes="episodes",
             coverage="coverage",pairs="pair_summary",orders="second",direction="directions",
             online="online",ranks="online_rank",checks="run_sensitivity",curve="reminders",
             dense="dense_timing",own="own_waves",intervals="uncertainty")
    for key,name in tables.items():
        a=read(name)
        if key=="matched":a=a[a.scope.isin(["enhanced_repeat","enhanced_confirmed","all","enhanced_two","enhanced_short"])]
        if key=="pairs":a=a[(a.scope.isin(["all","confirmed"]))&a.rule.isin(["balanced","plus","original"])]
        if key=="pairs":a=pd.concat([a,read("dense_results")],ignore_index=True)
        if key=="online":a=pd.concat([a[a.rule.isin(["balanced","plus","original","watch"])],read("dense_online")],ignore_index=True)
        payload[key]=records(a)
    source=(HERE/"review.html").read_text(encoding="utf8")
    for k,v in [("/*STYLE*/",(HERE/"review.css").read_text(encoding="utf8")),
                ("/*SCRIPT*/","\n".join((HERE/name).read_text(encoding="utf8") for name in
                                        ("review.js","chart.js","controls.js","report.js"))),
                ("/*PAYLOAD*/null",json.dumps(payload,separators=(",",":"),ensure_ascii=False,
                                               allow_nan=False).replace("<","\\u003c"))]:
        assert source.count(k)==1
        source=source.replace(k,v)
    (OUT/"index.html").write_text(source,encoding="utf8")
    print("report",len(source),len(library),len(cases),flush=True)


if __name__=="__main__":assemble()
