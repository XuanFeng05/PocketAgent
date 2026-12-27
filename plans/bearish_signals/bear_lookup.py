"""Read a dated, independently generated bearish snapshot with no order or live links."""
import argparse,json
from core import OUT,np,pd,data,bit,shock,inverse_cache,tradable
from screens import build
from archive import library


def point(m,inv,t):
    r=m.bar[t]
    live=r["valid"]>0
    ix=np.flatnonzero(live)
    rec,masks=build(m,t,inv,ix,False)
    dual=rec["b"]>=.2 and rec["a"]>=.1
    inverse=rec["ib"]>=.2 and rec["ia"]>=.1
    def blank():return np.zeros(len(m.names),dtype=bool)
    def present(key):
        z=blank();z[ix]=masks[key]
        return z
    active=present("climax_q")
    k=present("climax")
    place=np.zeros(len(r),int)
    selected=np.flatnonzero(k)
    place[selected[np.argsort(-r["d"][selected],kind="stable")]]=np.arange(1,k.sum()+1)
    explanation=np.select([~live,r["px"]<2,r["amt"]<3e7,~bit(r,21),~shock(r),~active],
                          ["资料不足或无有效交易","股价小于 2 元","20 日成交额代理不足 3,000 万元",
                           "偏离 EMA26 未达 10%","未达到异常成交量","超涨放量组内未进前五分之一"],
                          default="异常量超涨，进入溢价前五分之一")
    names=library().names
    df=pd.DataFrame(dict(symbol=m.names,name=[names.get(s,"") for s in m.names],date=m.days[t],
              active=live,price=np.where(r["px"]>0,r["px"],np.nan),premium=np.where(live,r["d"],np.nan),
              atr_units=np.where(live,r["z"],np.nan),vol=np.where(live,r["vol"],np.nan),
              record=bit(r,86),amount=np.where(live,r["amt"],np.nan),rank=place,pool=int(k.sum()),
              cutoff=int(active.sum()),alert20=active,alert5=present("gap20"),mirror=present("mirror")&dual,
              inverse=present("inverse")&inverse,reason=explanation))
    context=dict(date=m.days[t],valid=rec["n"],above10=rec["b"],above3atr=rec["a"],
               inverse10=rec["ib"],inverse3atr=rec["ia"],dual=bool(dual),inverse=bool(inverse),
               pool=int(k.sum()),alerts=int(active.sum()))
    return context,df


def main():
    parser=argparse.ArgumentParser(description="查询沪深历史看空提示，只读本地缓存")
    parser.add_argument("symbol",nargs="?",help="六位股票代码，可含 .SH 或 .SZ")
    parser.add_argument("--date",help="交易日期，缺省为档案末日")
    parser.add_argument("--json",action="store_true")
    args=parser.parse_args()
    m=data()
    t=m.end-1 if args.date is None else m.index(args.date)
    if t>=m.end or (args.date and m.days[t]!=args.date):
        parser.error("日期不在本地交易日历中，请输入 YYYY-MM-DD。")
    state,frame=point(m,inverse_cache(m),t)
    if args.symbol:
        code=args.symbol.strip().upper()
        chosen=frame[frame.symbol.eq(code) if "." in code else frame.symbol.str[:6].eq(code)]
        if chosen.empty:parser.error("该股票不在本地沪深股票档案。")
    else:chosen=frame[frame.alert20].sort_values("rank")
    if args.json:
        state["records"]=json.loads(chosen.to_json(orient="records",force_ascii=False,double_precision=8))
        print(json.dumps(state,ensure_ascii=False,indent=2))
    else:
        print(f"{state['date']} 收盘 \u00b7 {state['valid']} 只有效 \u00b7 异常量超涨 {state['pool']} 只 \u00b7 提示 {state['alerts']} 只")
        print(chosen[["symbol","name","premium","vol","record","rank","reason"]].round(4).to_string(index=False))
        print("仅描述历史技术状态，提示不代表即时见顶或可以实际融券。")


if __name__=="__main__":main()
