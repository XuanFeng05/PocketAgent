"""Ex ante menu. Key, name and threshold definitions do not inspect outcome labels."""
from dataclasses import dataclass,asdict
from frozen import np,pd,MODES,LONG,SHORT,NORMAL,HOT,bit,save,profit


@dataclass(frozen=True)
class Plan:
    key:str
    side:int
    group:str
    label:str
    test:str=""
    when:int=0
    cap:int=60
    guard:str=""
    level:float=0.
    start:int=1
    def export(self):return asdict(self)


def menu():
    long=[Plan("L20",1,"control","原多头 · 最多 20 日",cap=20)]
    for n in [30,40,60]:
        long.append(Plan("L"+str(n),1,"control",f"全体延至 {n} 日",cap=n))
    # Principle: allow a rebound that is becoming a trend to continue.
    conditions={
      "pay":"扣费已盈利","under":"仍未盈利","pay10":"已赚至少 10%","mid":"盈利不足 10%",
      "ma26":"站上 EMA26","ma13":"站上 EMA13","below":"仍低于 EMA26","slope":"EMA13 比 5 日前高",
      "trend":"站上 EMA26 且 EMA13 上行","both":"站上 EMA26 且 EMA13 高于 EMA26",
      "week":"周双均线上升","rest":"周双均线尚未同升",
      "firm":"收盘处于此前 20 日内高位","recover":"还有折价但近 5 日回升",
      "fade":"此前盈利现已回吐至少 5 个点","strong":"近 5 日继续上涨",
      "slowing":"近 5 日涨幅不大于零","vol":"今日量低于均量","efi":"EFI13 为正",
      "rsi":"RSI 处在 50 至 70","lead":"近 5 日强于市场","lag":"近 5 日弱于市场",
      "broad":"过半股票在 EMA26 上","calm":"市场深跌占比低于 5%","cool":"市场超涨占比低于 5%",
      "healthy":"过半股票在均线上且市场不过热","riskon":"市场 5 日回报为正",
      "thrust":"站上 EMA26、EMA13 上行且市场过半站回均线",
      "nohot":"站上 EMA26、EMA13 上行且未异常放量","weak_recovery":"仍亏损且近 5 日涨",
      "recent_high":"过去 5 日收盘创新高","near":"偏离 EMA26 在 5% 内"}
    for key,note in conditions.items():
        for n in [40,60]:
            long.append(Plan(f"keep_{key}_{n}",1,"long",f"{note}，延至 {n} 日",key,19,n))
    for key in ("trend","pay","ma26","broad","thrust","lead","below","nohot","always"):
        note=conditions.get(key,"继续持有")
        for n in [40,60]:
            for guard,label in [("lost26","低于 EMA26"),("lost13","低于 EMA13"),
                                ("trail8","收盘回撤 8%"),("lost5","收破前 5 日低点")]:
                long.append(Plan(f"{guard}_{key}_{n}",1,"long",
                                 f"{note}，延至 {n} 日，{label}则退出",key,19,n,guard,start=20))
    short=[Plan("S60",-1,"control","原空头 · 最多 60 日")]
    for n in [5,10,20,30,40]:
        short.append(Plan("S"+str(n),-1,"control",f"全部最多 {n} 日",cap=n))
    filters={
      "noheat":"市场全部超涨比例低于 20%","cool":"市场超涨比例低于 5%","notdual":"未触发过热双门槛",
      "steady":"市场 5 日涨幅不足 5%","quiet":"市场 20 日涨幅不足 10%",
      "no_relief":"此前 20 日没有大面积超跌","less_vol":"市场波动低于历史滚动上四分位",
      "stable_day":"全市场当日涨幅不超过 2%","notup":"市场中在均线上方的不足七成",
      "moderate":"市场近 5 日超涨占比低于 20%","stock_calm":"相对 ATR 低于 6%",
      "notrich":"超涨小于 50%","normal_d":"偏离在 20% 至 50%","notstrong":"周双均线未同时上行",
      "weak":"收在日内下半区","not_limit":"信号日未涨停","no_run":"未连续上涨 3 日",
      "avoid_top":"未收在当日最高区","normal_speed":"过去 5 日涨幅不足 40%",
      "triple":"成交量达到均量 3 倍","both":"量创 60 日新高且达到 3 倍",
      "active":"成交额代理至少 1 亿","no_efi":"EFI2 未创 60 日新高",
      "not_both":"周均线走强和当日涨停不同时满足",
      "weak52":"此前 60 日至此前 5 日涨幅低于 30%",
      "panic_gate":"市场超涨不足 20% 且最近 5 日市场未涨 5%",
      "avoid_crowd":"市场不过热且个股未收于涨停",
      "cold_slow":"市场不过热且无个股连续 3 日涨",
      "tame":"市场不过热且股价溢价不足 50%",
      "not_violent":"市场不过热且股票相对 ATR 小于 6%",
      "no_surge":"信号日未涨停且短期未连续上涨 3 日",
      "early":"此前 5 个交易日未出现同一提示",
      "late":"此前 5 个交易日已出现过同一提示"}
    for key,note in filters.items():
        short.append(Plan("admit_"+key,-1,"screen",note,key))
    # Reports separate rules, not an optimizer or automatic position size.
    for n in [1,3,5,10,15,20,30,40]:
        for key,label in [("lose","仍未盈利"),("bad5","亏损至少 5%"),("bad10","亏损至少 10%"),
                          ("high","仍在 EMA26 上方"),("run","继续上涨"),
                          ("failed","仍未盈利且站在 EMA26 上"),
                          ("giveback","盈利达到 10%"),("never","尚未回落 5%")]:
            if n<5 and key in ("run","never"):continue
            short.append(Plan(f"clock_{key}_{n}",-1,"recheck",f"第 {n} 日{label}，次开退出",key,n))
    for n in [8,10,15,20,25,30,40,50]:
        short.append(Plan(f"ceil{n}",-1,"protection",f"上涨 {n}% 后盘中回补",guard="intraday",level=n/100,start=2))
        short.append(Plan(f"cstop{n}",-1,"protection",f"收盘上涨 {n}% 后次开回补",guard="close_stop",level=n/100))
    for n in [1.5,2,3,4,6]:
        short.append(Plan(f"astop{n:g}",-1,"protection",f"收盘上涨 {n:g} ATR 后次开",guard="atr_stop",level=n))
    for n in [3,5,10]:
        short.append(Plan(f"newhigh{n}",-1,"protection",f"收盘突破此前 {n} 日最高价且亏损",guard="break",level=n,start=n+1))
    for at in (10,20):
        for n in (15,20,30):
            short.append(Plan(f"combine{at}_{n}",-1,"protection",
                f"收盘上涨 {n}% 或第 {at} 日未盈利，次开回补","lose",at,guard="close_stop",level=n/100))
    for n in (10,15,20,30):
        short.append(Plan(f"sprofit{n}",-1,"protection",f"收盘下跌 {n}% 后次开回补",guard="profit",level=n/100))
    return long+short


PLANS=menu()
BY_ID={r.key:r for r in PLANS}
assert len(PLANS)==len(BY_ID)
PRIOR={"long":"lost26_trend_40","short":"clock_lose_20"}
BASE={1:"L20",-1:"S60"}
