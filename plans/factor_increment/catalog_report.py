"""Assemble one record per tested side and condition. Code only; all outputs remain local."""
from increment_data import *
from event_study import lock
from concentration import causal_active
import base64,zlib

GROUP=["主候选","低频观察","探索线索","未通过","证据不足","无法定向"]
HIGHLIGHTS={
    1:["menu_buy_broad","market_down","prior_022","menu_buy_far_calm","prior_082","prior_051","prior_030",
       "origin_original","amount_shock","market_dual","rank1_r5","prior_033","force_half","prior_000"],
    -1:["jump1","prior_093","menu_sell_latest_sideline","pulse_fast","menu_sell_new_r","menu_sell_near_r",
        "menu_sell_new5_r","menu_sell_v_rsi","amount_two","amount_repeat","prior_057","prior_034","force_half"]}

def records(df):
    return json.loads(df.to_json(orient="records",force_ascii=False,double_precision=10))


def keyed(df,columns,extra=()):
    out={}
    for r in records(df[["side","key",*extra,*columns.split()]]):
        token=(r.pop("side"),r.pop("key"))
        if extra:
            key="|".join(str(r.pop(a)) for a in extra)
            out.setdefault(token,{})[key]=r
        else:
            assert token not in out
            out[token]=r
    return out


def label(a,states):
    if a.review.any():return GROUP[0]
    if (a.support&a.aligned&(a.holm<.05)&(a.retention<.2)&(a.lift_net>0)).any():return GROUP[1]
    if a.keep.iloc[0]<0:return GROUP[5]
    if not a.support.any():return GROUP[4]
    if a.candidate.any() or (a.path_ok&a.aligned&(a.bh<.05)).any():return GROUP[2]
    return GROUP[3]


def display_name(key,title):
    names={"menu_buy_broad":"双重超跌日，个股折价超 10% 且非异常量","jump1":"当日上涨至少 9.5%",
           "jump-1":"当日下跌至少 9.5%","prior_093":"收盘位于全天振幅顶部 10%",
           "menu_sell_latest_sideline":"收盘创 20 日新高，明显超涨且收在顶部 10%",
           "menu_sell_new_r":"收盘创 20 日新高且 RSI14 ≥ 70",
           "menu_sell_near_r":"接近前 20 日高点且 RSI14 ≥ 70",
           "menu_sell_new5_r":"收盘创 5 日新高且 RSI14 ≥ 70",
           "menu_sell_v_rsi":"20 日新高且 RSI14 ≥ 70，或该状态的次日收跌",
           "market_down":"至少 80% 的有效股票低于 EMA26","prior_082":"上涨且量比 ≥ 1.5",
           "pulse_fast":"同股同方向在 5 个市场日内再次提示","prior_051":"RSI14 低于 20",
           "menu_buy_far_calm":"EMA26 下偏超 10% 或 3 ATR，且无异常量"}
    return names.get(key,title)


def collect():
    q,x=inputs();labels,v=features()
    main=read("verdict")
    alltab=pd.read_parquet(OUT/"effects.parquet")
    signals=keyed(alltab[alltab.period=="test"],
         "n yes no unknown days days_left days_right paired_left paired_right yes_net no_net yes_win no_win yes_natural no_natural delta low high price_delta within tier_days kept_n kept_net kept_win kept_price retention lift_net lift_win skip_loss miss_win",["horizon"])
    trade=read("replays")
    active=keyed(trade[trade.period=="test"],
       "n dates net win median p05 p01 p95 date_net name_net extreme loss10 blown worst path20 path05 path100 avg_days marked realized fees30 lift_net lift_win lift_date_net lift_p05 retention same left_by_admission left_by_shift skip_loss skip_win skip_flat skip_loss_pct miss_win_pct saved_loss missed_profit added added_win added_loss added_net contribution pnl_change")
    by_period=keyed(trade,"n dates net win date_net lift_net lift_date_net lift_win lift_p05 contribution",["period"])
    raw=read("concentration")
    sums=keyed(raw,"effective_dates big_day big_n big_pct big5_pct start60 end60 share60 omit60 date_win omit_top omit5")
    r=read("ranks_by_day")
    rank=keyed(r[r.period=="test"],"seats crowded split base net diff lo hi win ref_win holm",["k"])
    t=read("turns");turn=keyed(t[t.period=="test"],"n hits targets precision recall groups survive rate last lost rate_active")
    w=read("waiting")
    wait=keyed(w[(w.period=="test")&(w.horizon==20)].assign(side=-1),"base n invalid net median better worse10 sold_next diff lo hi whole_delta")
    a=read("exit_opportunities")
    held=keyed(a[a.period=="test"].assign(side=-1),"held by_signal exit_rejected")
    raw=read("last_turns")
    last=keyed(raw[(raw.period=="test")&(raw.scope=="confirmed")&(raw.side==raw.applied)],"n win net med_days")
    z=read("decompose");separate=keyed(z[z.group=="live"],"diff dates within win win_dates win_within")
    d=read("uncertainty");bands=keyed(d[(d.metric=="return")&(d.cluster.astype(str)=="120")],"lo hi fixed_lo fixed_hi")
    checks=keyed(main,"train_enough enough support aligned qualified review path_ok holm bh p early_delta middle_delta late_delta old_delta early_within middle_within late_within",["horizon"])
    output=[]
    for (s,k),table in main.groupby(["side","key"],sort=False):
        first=table.iloc[0];side=int(s);tid=(side,k);pick=int(first.keep)
        horizons=table.loc[table.review,"horizon"].astype(str).tolist()
        stage=label(table,labels)
        row=dict(code=k,id=int(first.id),side=side,family=first.family,source=first.source,name=display_name(k,first.label),
                 tag=stage,passed=horizons,keep=pick,market=bool(first.market),canonical=first.canonical_key,
                 same=int(first.polarity),order=HIGHLIGHTS[side].index(k) if k in HIGHLIGHTS[side] else 200,
                 verdict=checks[tid],h=signals[tid])
        for title,collection in [("tr",active),("p",by_period),("turn",turn),("sum",sums),("rank",rank),
                                  ("wait",wait),("exits",held),("last",last),("split",separate),("bands",bands)]:
            row[title]=collection.get(tid,{})
        output.append(row)
    assert len(output)==866
    output.sort(key=lambda a:(-a["side"],a["order"],GROUP.index(a["tag"]),a["id"]))
    ref=read("replay_base");events_=read("event_base")
    priors=keyed(ref.assign(key="baseline"),"net win n dates date_net path05 p05 median extreme path20 path100 blown avg_days fees30",["period"])
    baseline={str(s):dict(trade=priors[s,"baseline"],turn=turn[s,"baseline"],
             events=records(events_[(events_.period=="test")&(events_.side==s)])) for s in SIDES}
    return output,baseline


def chinese_csv(d):
    for s,title in [(1,"买点"),(-1,"卖点")]:
        lines=[]
        for r in d:
            if r["side"]!=s:continue
            get=lambda k:r["tr"].get(k)
            fields={"编号":r["code"],"分类":r["family"],"来源":r["source"],"状态":r["name"],
                "早期确定的处理":{1:"保留该状态",0:"跳过该状态",-1:"无法确定"}[r["keep"]],
                "检验结论":r["tag"],"通过期限":"/".join(r["passed"]),"同义或互补代表":r["canonical"],
                "逐股计价笔数":get("n"),"逐股胜率":get("win"),"胜率变化":get("lift_win"),
                "笔均净收益":get("net"),"笔均变化":get("lift_net"),"日期等权":get("date_net"),
                "日期等权变化":get("lift_date_net"),"收益第五百分位":get("p05"),"持有期内最差收益第五百分位":get("path05"),
                "最终净亏一成以上占比":get("loss10"),"补进笔数":get("added"),"减少亏损笔数":get("skip_loss"),
                "减少盈利笔数":get("skip_win"),"原本盈利被排除比例":get("miss_win_pct"),
                "原本亏损被排除比例":get("skip_loss_pct"),"按原笔数摊薄的等额增量":get("contribution"),
                "日期结构影响":r["split"].get("dates"),"同日剩余差异含入场移动":r["split"].get("within"),
                "最大单日交易占比":r["sum"].get("big_pct"),"前五日占比":r["sum"].get("big5_pct"),
                "每条近转折比例":r["turn"].get("precision"),"原重复串至少一次接近比例":r["turn"].get("rate"),
                "每日期望五名额增量":r["rank"].get("5",{}).get("diff"),"延迟卖出均价变化":r["wait"].get("net")}
            for h,obs in r["h"].items():
                for code,label0 in [("kept_n","保留提示数"),("kept_net","提示净均值"),("kept_win","提示胜率"),
                   ("delta","同日或择时两组净收益差"),("low","区间下限"),("high","区间上限"),("within","同来源差")]:
                    fields[h+"日"+label0]=obs.get(code)
                if h in r["verdict"]:fields[h+"日校正p"]=r["verdict"][h]["holm"]
            lines.append(fields)
        save(pd.DataFrame(lines),title+"增量全表")


def publish():
    data,base=collect();chinese_csv(data)
    pack=dict(rows=data,base=base,tags=GROUP,periods=TITLES,tape=obj("inspection"))
    for key,src in [("variant","replay_variants"),("detail","sell_decomposition"),("periods_rank","variant_ranks"),
                    ("limits","limit_exposure"),("risk","scenarios"),("year","trade_years")]:
        x=read(src)
        if key=="detail":x=x[(x.period=="test")&(x.key.isin(["jump","high","repeat","upper"]))&
                                      x["sub"].isin(["all","other"])]
        if key=="periods_rank":x=x[x.k==5]
        pack[key]=records(x)
    view=(HERE/"catalog.html").read_text(encoding="utf8")
    view=view.replace("/*STYLE*/",(HERE/"catalog.css").read_text(encoding="utf8"))
    js="\n".join((HERE/src).read_text(encoding="utf8") for src in ["catalog.js","inspector.js","event_ui.js"])
    view=view.replace("/*JS*/",js)
    view=view.replace("/*DATA*/null",json.dumps(pack,allow_nan=False,ensure_ascii=False,
                               separators=(",",":")).replace("<","\\u003c"))
    (OUT/"index.html").write_text(view,encoding="utf8")
    print(len(data),len(view),flush=True)


if __name__=="__main__":publish()
