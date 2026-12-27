"""Fixed before inspecting exit-strategy payoffs. Percentages use decimals."""
from dataclasses import dataclass,asdict


@dataclass(frozen=True)
class Rule:
    key:str
    family:str
    label:str
    take:float=0.
    stop:float=0.
    take_atr:float=0.
    stop_atr:float=0.
    arm:float=0.
    trail:float=0.
    arm_atr:float=0.
    trail_atr:float=0.
    breakeven:bool=False
    previous:bool=False
    day:int=20
    logic:str=""
    trigger:int=0
    threshold:float=0.
    wait:int=0
    def record(self):return asdict(self)


def catalog():
    out=[Rule("hold20","基准","固定持有 20 日")]
    def add(*args,**kwargs):out.append(Rule(*args,**kwargs))
    for k in (5,10,15):
        add(f"time{k}","时间","固定持有 %d 日"%k,day=k)
    for k in (5,8,10,15,20,25,30,40):
        add(f"tp{k}","固定止盈",f"上涨 {k}% 止盈",take=k/100)
    for k in (5,8,10,12,15,20):
        add(f"sl{k}","固定止损",f"下跌 {k}% 止损",stop=k/100)
    for k in (10,15,20,30):
        for l in (5,8,10,15):
            add(f"box{k}_{l}","固定双边",f"止盈 {k}% / 止损 {l}%",take=k/100,stop=l/100)
    for k in (1,2,3,4,6):
        add(f"tpA{k}","ATR 边界",f"止盈 {k} ATR",take_atr=k)
    for k in (.5,1,1.5,2,2.5,3):
        add(f"slA{int(10*k)}","ATR 边界",f"止损 {k} ATR",stop_atr=k)
    for k,l in [(1,.5),(2,1),(3,1.5),(4,2),(6,3)]:
        add(f"boxA{k}","ATR 边界",f"止盈 {k} / 止损 {l} ATR",take_atr=k,stop_atr=l)
    for k in (5,10,15,20):
        add(f"be{k}","保本",f"涨 {k}% 后保本",arm=k/100,breakeven=True)
    for k in (5,10,15,20):
        for d in (3,5,8,10):
            add(f"tr{k}_{d}","百分比跟踪",f"涨 {k}% 后回落 {d}%",arm=k/100,trail=d/100)
    for k,d in [(5,5),(10,5),(10,8),(10,10),(15,8),(20,10)]:
        add(f"trailstop{k}_{d}","跟踪加止损",f"涨 {k}% 后回落 {d}% / 止损 10%",arm=k/100,trail=d/100,stop=.1)
        add(f"prior{k}_{d}","次日更新",f"涨 {k}% 后按昨日最高回落 {d}%",arm=k/100,trail=d/100,previous=True)
    for k,d in [(1,.25),(1,.5),(1,1),(2,1),(2,1.5),(2,2),(3,1.5),(3,2),(4,2)]:
        key=f"atr{k}_{int(d*100)}"
        add(key,"ATR 跟踪",f"涨 {k} ATR 后回落 {d} ATR",arm_atr=k,trail_atr=d)
    add("userATR","跟踪加止损","涨 1 ATR 回落 0.25 ATR / 止损 0.5 ATR",arm_atr=1,trail_atr=.25,stop_atr=.5)
    for k,d,l in [(2,1,2),(2,2,2),(3,1.5,2),(3,2,3)]:
        add(f"atrdual{k}_{int(d*100)}","跟踪加止损",f"涨 {k} ATR 后回落 {d} / 止损 {l} ATR",arm_atr=k,trail_atr=d,stop_atr=l)
    for k in [5,8,10,15]:
        add(f"closeSL{k}","收盘确认",f"收盘跌 {k}% 后次开止损",logic="close_sl",threshold=k/100)
    for k in (10,15,20):
        add(f"closeTP{k}","收盘确认",f"收盘涨 {k}% 后次开止盈",logic="close_tp",threshold=k/100)
    for k,d in [(5,5),(10,5),(10,8),(15,8),(20,10)]:
        add(f"closeTR{k}_{d}","收盘确认",f"收盘涨 {k}% 再回落 {d}% 后次开",logic="close_trail",arm=k/100,trail=d/100)
    for k in (3,5,10,15):
        for x in (0,5):
            label=f"第 {k} 日仍不盈利" if x==0 else f"第 {k} 日仍亏 ≥{x}%"
            add(f"fail{k}_{x}","修复超时",label+"，次开退出",logic="timeout",trigger=k,threshold=x/100)
    for n in (13,26):
        add(f"ema{n}","均线修复",f"收盘站回 EMA{n}，次开兑现",logic="ema",trigger=n)
        add(f"lost{n}","均线修复",f"站回后再失 EMA{n}，次开退出",logic="lost",trigger=n)
    add("fixedmean","均线修复","触及买入信号日 EMA26",logic="mean")
    add("failure26","均线修复","持有后连续 3 收盘低于 EMA26",logic="three")
    add("brecover","市场状态","深跌股占比低于 10% 后次开",logic="market_relief",threshold=.10)
    add("brecover5","市场状态","深跌股占比低于 5% 后次开",logic="market_relief",threshold=.05)
    add("brelapse","市场状态","深跌股占比回落至 10% 下又升至 20%",logic="relapse")
    add("bpanic","市场状态","深跌股占比比入场信号日多 20 个百分点",logic="panic")
    add("efi","反弹转弱","盈利后 EFI2 转负，次开退出",logic="efi")
    add("efi13","反弹转弱","盈利后 EFI13 转负，次开退出",logic="efi13")
    add("hot","反弹转弱","盈利后出现异常放量，次开退出",logic="hot")
    add("rsi70","反弹转弱","RSI14 ≥70 后次开兑现",logic="rsi")
    add("upper","反弹转弱","触及布林上轨后次开兑现",logic="upper")
    for k in (3,5,10):
        add(f"break{k}","反弹转弱",f"浮盈曾到 10% 后收盘失守前 {k} 日低点",logic="break",trigger=k,arm=.10)
    assert len(out)==len({x.key for x in out})
    return out


PRIMARY="trailstop10_8"
RULES=catalog()
LOOKUP={x.key:x for x in RULES}
