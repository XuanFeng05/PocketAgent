"""Join previously studied close-time states to the exact baseline prompts, by stock and trading day."""
from increment_data import *
from turns import UPVOL,WKUP,WKDOWN
from priority import pool


def historical(lib,q,x,amended):
    m=data()
    assert np.array_equal(m.days,q.days)
    assert np.array_equal(q.stocks.symbol.to_numpy(),m.names)
    a=m.bar[x.t,x.s]
    assert a["valid"].all()
    packed=np.unpackbits(a["flags"],bitorder="little",axis=1)[:,:len(LABELS)]
    with np.load(amended) as g:
        idx=g["idx"];revised=g["marks"]
        corrections=(packed[idx]!=revised).sum(axis=0)
        packed[idx]=revised
    for j,(group,title) in enumerate(LABELS):
        lib.add("prior_%03d"%j,group,title,packed[:,j]>0,src="历史百项")
    save(pd.DataFrame(dict(key=[f"prior_{k:03d}" for k in range(len(LABELS))],
                              amended=corrections)),"adjustments")
    print("frozen",len(LABELS),"reviewed",len(idx),"changes",corrections.sum(),flush=True)


def previous(lib,q,x,sets):
    for index,side in enumerate(SIDES):
        stem=["buy","sell"][index]
        eligible=x.d==side
        info=pd.read_csv(TURNS/(stem+"_options.csv"))
        with np.load(TURNS/(stem+"_raw.npz")) as store:
            assert set(info.key)==set(store.files)
            for r in info.itertuples():
                a=store[r.key]
                loc=np.searchsorted(a,x.z)
                match=a[np.minimum(loc,len(a)-1)]==x.z if len(a) else np.zeros(x.n,bool)
                lib.add("menu_"+stem+"_"+r.key,"旧规则·"+r.kind,r.title,match,eligible,src="旧规则")
        earlier=pool(q,sets,side,"old");later=pool(q,sets,side,"full")
        for key,(name,events_) in later.items():
            combined_=np.union1d(events_,earlier[key][1])
            lib.add("priority_"+stem+"_"+key,"优先级试验",name,np.isin(x.z,combined_),eligible,src="优先级")
    for k,label in [("original","原始强信号"),("extra","短期补报"),("balanced_only","有条件延长提示"),
             ("plus","仅原始与短期补报"),("watch","仅按价格延长也会提示"),
             ("cap3","每段限三条也会提示"),("focus","中频版本也会提示"),("wide","高覆盖版本也会提示")]:
        both=sets[k]
        flag=np.where(x.d==1,np.isin(x.z,both[0]),np.isin(x.z,both[1]))
        lib.add("origin_"+k,"提示来源",label,flag,src="结构")
    for name,note,condition in [
        ("first","当前串首次",x.rank==1),("second","当前串第 2 次",x.rank==2),
        ("third","当前串第 3 次起",x.rank>=3),("late","当前串第 5 次起",x.rank>=5),
        ("sixth","当前串第 6 次起",x.rank>=6),("more","提示较上次收盘更极端",x.step>1.e-9),
        ("record","首条或本串再创新极值",x.new),("fast","5 日内重复", (x.rank>1)&(x.gap<=5)),
        ("soon","20 日内重复",(x.rank>1)&(x.gap<=20)),
        ("further","较前次再走 3%",x.step>=.03)]:
        lib.add("pulse_"+name,"提示顺序",note,condition,src="结构")


def extended(lib,q,x):
    e=events();aux=lab();v=bench()
    ev=e["s"].astype("i4")*q.T+e["t"]
    where=np.minimum(np.searchsorted(ev,x.z),len(ev)-1)
    known=ev[where]==x.z
    a=e[where];b=aux[where];w=v[where]
    ready=known&(b["ready"]!=0)
    past=known&(w["complete40"]!=0)
    typ=x.d*a["code"]
    for code,title,flag in [("two","连续两日靠近零轴",typ>=3),
          ("half","连续两日靠近并减半",typ==4),("gentle","连续两日靠近但未减半",typ==3),
          ("first","首日靠近",b["first"]==x.d),("slow2","EFI13 连续两日靠近",x.d*a["slow"]>=3),
          ("slow4","EFI13 连续靠近并减半",x.d*a["slow"]==4),
          ("delta","价格差 EMA2 连续靠近并减半",x.d*b["price"]==4),
          ("without","EFI2 满足但价格版不满足",(typ==4)&(b["price"]*x.d!=4)),
          ("spike","同侧 EFI2 达到常态两倍",b["ext"]==x.d),
          ("old","昨日同侧力量极端",w["previous"]==x.d),
          ("recoil","极端压力后反向过零",b["cross"]==x.d),
          ("return","极端压力后向零轴回转",b["recover"]==x.d),
          ("div","二次收盘极值的 EFI2 背离",(b["div_side"]==x.d)&(b["fpos"]==1)),
          ("firm","二次收盘极值但没有 EFI2 背离",(b["div_side"]==x.d)&(b["fpos"]==0))]:
        lib.add("force_"+code,"力量与背离",title,flag,ready if code not in ("two","half","gentle","slow2","slow4") else known,src="EFI扩展")
    probes=pd.read_parquet(EXT/"probes.parquet",filters=[("window","==",20)])
    for label,column in [("EFI2","ef2"),("EFI13","ef13"),("纯价格2","dp2"),("纯价格13","dp13")]:
        for gate in (0,1):
            keep=np.zeros(x.n,bool)
            for side in SIDES:
                stamp=probes[(probes.side==side)&probes.reclaim&(probes[column]==gate)].index0
                keep|=(x.d==side)&np.isin(where,stamp)
            lib.add(f"probe_{column}_{gate}","力量与背离",label+" 二次越界收回"+("且背离" if gate else "但未背离"),keep,ready,src="EFI扩展")
    vol=w["vol"];shock=w["shock"]>0;recent=w["v_time20"]
    for k,label,flag,allow in [
        ("low","量比 < 1",vol<1,known),("quiet","量比 ≤ 0.5",vol<=.5,known),
        ("one_half","量比 ≥ 1.5",vol>=1.5,known),("two","量比 ≥ 2",shock,known),
        ("three","量比 ≥ 3",vol>=3.,known),("past","前 20 日出现两倍量",recent>0,past),
        ("past_two","前 20 日至少两次两倍量",recent>=2,past),
        ("first","今日首次两倍量",shock&(recent==0),past),("repeat","今日重复两倍量",shock&(recent>0),past),
        ("neither","今天及此前 20 日均无两倍量",~shock&(recent==0),past),
        ("price","价格压力达常态两倍",w["price"]*x.d>=2.,ready),("shock","量创 60 日高或量比 ≥ 3",(q.f["mask"][x.s,x.t]&UPVOL)>0,np.ones(x.n,bool)),
        ("vol_efi","EFI 极端且成交量达两倍",shock&(b["ext"]==x.d),ready)]:
        lib.add("amount_"+k,"量能与压力",label,flag,allow,src="量价研究")
    trend=np.where(x.d==1,(a["flags"]&UP)>0,(a["flags"]&DOWN)>0)
    band=np.where(x.d==1,(a["flags"]&BAND)>0,(a["flags"]&SELL_BAND)>0)
    outer=np.where(x.d==1,(a["flags"]&OUTSIDE)>0,(a["flags"]&SELL_EXT)>0)
    for k,title,flag in [("week","完整周 EMA13 与 EMA26 同向",trend),
          ("pull","周线同向且 EFI2 位于回调一侧",trend&(typ>0)),
          ("band","当日极值进入 EMA 带",band),("extend","当日极值进入含 1 ATR 延伸的带",band|outer),
          ("user","原 EMA／EFI／ATR 的 OR 入场",trend&(band|(outer&(typ==4)))),
          ("and","双均线带含 1 ATR 且 EFI2 满足",trend&(band|outer)&(typ==4)),
          ("strict","仅均线带且 EFI2 满足",trend&band&(typ==4))]:
        lib.add("user_"+k,"原趋势条件",title,flag,known,src="趋势")
    print("linked",known.sum(),ready.sum(),past.sum(),flush=True)


def fixed():
    q,x=inputs()
    lib=Library(x);sets=load_sets(True,True,True)
    extended(lib,q,x)
    previous(lib,q,x,sets)
    lib.export("extended")
    print("stored",len(lib.codes),flush=True)


if __name__=="__main__":fixed()
