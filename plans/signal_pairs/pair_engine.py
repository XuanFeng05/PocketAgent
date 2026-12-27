"""Signal-time state machines. Positions and transition clocks are separate for each symbol."""
from dataclasses import dataclass
from pair_data import (np,pd,BUY,SELL,BUY_C,SELL_C,VALID,BLOCK,JUMP,SHORT_OK,STRICT_BUY,
                       STRICT_SELL,STRICT_BC,STRICT_SC,LONG,SHORT,NORMAL,ANCHOR,HOT,FEE)


@dataclass(frozen=True)
class Policy:
    name:str
    label:str
    buy:str="daily"
    sell:str="strong"
    exit_on:str="opposite"
    cap:int=0
    delay:int=0
    strict:bool=False
    price_test:bool=False
    short_cap:int=0
    local_cover:bool=False


BASE=Policy("reverse","首次反向信号")
RULES=[BASE,
       Policy("quiet3","反向提示停止 3 日",delay=3),
       Policy("quiet1","反向提示停止 1 日",delay=1),
       Policy("both_grade","正常量或放量均可开空和平多",sell="either"),
       Policy("normal","只用正常量超涨为反向",sell="normal"),
       Policy("soft","正常量可平多，只有放量可开空",sell="soft"),
       Policy("follow","放量后 20 日内正常量也可平多",sell="follow"),
       Policy("nohot","市场过热时忽略放量看空",sell="nohot"),
       Policy("anchor","沿用每 20 日去重的多头日期",buy="anchor"),
       Policy("price_test","开空另要求开盘不低于参考价",price_test=True),
       Policy("strict5","以 5% 价格边界作压力测试",strict=True)]
for n in (5,10,20,60):
    RULES.extend([Policy("cap"+str(n),f"反向或第 {n} 日先到即平",cap=n),
                  Policy("time"+str(n),f"固定持有 {n} 日",exit_on="time",cap=n)])
CAT={x.name:x for x in RULES}
MODES={"long":1,"short":-1,"switch":0}


def profit(side,ratio,fee=FEE):
    if side==1:return ratio*(1-fee)/(1+fee)-1
    return (1-fee)-(1+fee)*ratio


def lower_bound(items,t):
    return int(items.searchsorted(t))


def next_item(items,t,end):
    k=lower_bound(items,t)
    return int(items[k]) if k<len(items) and items[k]<end else end


class Path:
    """All indices are exchange sessions; entry prices are known only on the next day."""
    def __init__(self,series):
        self.series=series
        self.o=series["op"]
        self.c=series["cl"]
        self.flags=series["flag"]
        self.sign=series["signal"]
        self.n=len(self.flags)
        self.barriers=np.flatnonzero(self.flags&BLOCK)
        self.jump=np.flatnonzero(self.flags&JUMP)
        self.trading=np.flatnonzero(self.flags&VALID)
        self._when={}
        self.raw={k:np.flatnonzero(self.sign&k) for k in (LONG,SHORT,ANCHOR,NORMAL)}
        self.raw["either"]=np.union1d(self.raw[SHORT],self.raw[NORMAL])
        self.raw["nohot"]=np.flatnonzero(((self.sign&SHORT)!=0)&((self.sign&HOT)==0))
        sell=self.raw[SHORT]
        weak=self.raw[NORMAL]
        prior=sell.searchsorted(weak)-1
        following=weak[(prior>=0)&(weak-sell[np.maximum(prior,0)]<=20)] if len(sell) else weak[:0]
        self.raw["follow"]=np.union1d(sell,following)
        self.raw["empty"]=self.raw[SHORT][:0]

    def permission(self,bit):
        if bit not in self._when:self._when[bit]=np.flatnonzero(self.flags&bit)
        return self._when[bit]

    def clocks(self,rule):
        buy=self.raw[ANCHOR if rule.buy=="anchor" else LONG]
        sell=self.raw[{"strong":SHORT,"normal":NORMAL,"soft":SHORT,"follow":SHORT}.get(rule.sell,rule.sell)]
        close_long=self.raw["either" if rule.sell=="soft" else "follow"] if rule.sell in ("soft","follow") else sell
        if rule.exit_on=="time":return buy,sell,self.raw["empty"],self.raw["empty"]
        if rule.local_cover and "local" not in self.raw:raise ValueError("missing local-only cover signal")
        return buy,sell,close_long,(self.raw["local"] if rule.local_cover else buy)


def entry_flag(side,strict=False):
    return (STRICT_BUY if side==1 else STRICT_SELL) if strict else (BUY if side==1 else SELL)


def close_flag(side,close,strict=False):
    if not close:return entry_flag(-side,strict)
    return (STRICT_SC if side==1 else STRICT_BC) if strict else (SELL_C if side==1 else BUY_C)


def intention(opp,own,entry,hi,policy,side=1):
    """At an opening we may see signals only through the preceding close."""
    signal=next_item(opp,entry,hi)
    cap=policy.short_cap if side==-1 and policy.short_cap else policy.cap
    timeout=entry+cap-1 if cap else hi
    # Decision at close j goes to open j+1. The standing deadline is a close order.
    if signal>=min(timeout,hi):
        return (timeout,True,"time",-1) if timeout<hi else (hi,False,"waiting",-1)
    if not policy.delay:
        return signal+1,False,"opposite",signal
    # A causal approximation to the last signal. A repeat on day k resets the
    # silence clock. A return of the original view ends the wait at that close.
    last=signal
    for j in range(signal+1,min(hi,timeout+1)):
        if next_item(opp,j,j+1)==j:last=j
        if next_item(own,j,j+1)==j or j-last>=policy.delay:
            return j+1,False,"quiet",signal
    if timeout<hi:return timeout,True,"time",signal
    return hi,False,"waiting_quiet",signal


def close_leg(path,entry,side,hi,due,at_close,cause,first,strict=False):
    """Unfilled exits remain active. Unknown adjustment segments are never crossed."""
    flags=path.flags
    out=hi;style="mark"
    if due<hi:
        if at_close and (flags[due]&close_flag(side,True,strict)):
            out=due;style="close"
        else:
            out=next_item(path.permission(close_flag(side,False,strict)),due+int(at_close),hi)
            if out<hi:style="open"
    stop=next_item(path.barriers,entry,hi)
    if stop<=out and stop<hi:
        return (stop,stop,"isolated","unknown",np.nan,np.nan,stop-entry,
                int(stop>due),max(0,stop-due),0,int(next_item(path.jump,entry+1,stop)<stop))
    stale=0
    if out<hi:
        status="closed"
        mark=out
        exit_price=path.c[out] if style=="close" else path.o[out]
    else:
        k=lower_bound(path.trading,hi)
        mark=int(path.trading[k-1])
        assert mark>=entry
        status="marked" if mark==hi-1 else "stale"
        stale=hi-1-mark
        exit_price=path.c[mark]
    ratio=exit_price/path.o[entry]
    days=out-entry+int(style=="close")
    locked=max(0,out-due)
    jump=int(next_item(path.jump,entry+1,min(out+1,hi))<min(out+1,hi))
    return (out,mark,status,style,float(ratio),float(profit(side,ratio)),
            days,int(locked>0),locked,stale,jump)


COLUMNS=("s rule mode side signal entry opposite due reason repeat first_repeat final_repeat "
         "stop mark status style ratio net days stuck wait stale jump").split()
FAILED="s rule mode side signal when reason".split()


def run(path,sid,lo,hi,policy=BASE,mode="switch",include_misses=False):
    allowed=MODES[mode]
    buy,sell,exit_long,exit_short=path.clocks(policy)
    can_buy=buy if allowed!=-1 else path.raw["empty"]
    can_short=sell if allowed!=1 else path.raw["empty"]
    cursor=lo
    rows=[];miss=[]
    while cursor<hi:
        left=next_item(can_buy,cursor,hi)
        right=next_item(can_short,cursor,hi)
        signal=min(left,right)
        if signal==hi:break
        assert left!=right
        side=1 if signal==left else -1
        entry=signal+1
        reason=None
        if entry>=hi:reason="not_yet"
        elif not path.flags[entry]&VALID:reason="suspended"
        elif not path.flags[entry]&entry_flag(side,policy.strict):reason="price_limit"
        elif side==-1 and policy.price_test and not path.flags[entry]&SHORT_OK:reason="quote_rule"
        if reason:
            if include_misses:miss.append((sid,policy.name,mode,side,signal,entry,reason))
            cursor=entry
            continue
        own,opp=(buy,exit_long) if side==1 else (sell,exit_short)
        due,close,why,first=intention(opp,own,entry,hi,policy,side)
        leg=close_leg(path,entry,side,hi,due,close,why,first,policy.strict)
        stop=leg[0]
        # Log all repeated same-side observations that could not be new entries.
        i=lower_bound(own,entry);j=lower_bound(own,stop)
        repeat=j-i
        rows.append((sid,policy.name,mode,side,signal,entry,first,due,why,repeat,
                     int(own[i]) if repeat else -1,int(own[j-1]) if repeat else -1,*leg))
        if stop>=hi:break
        cursor=stop
        if allowed==0 and leg[3]=="open":
            # Reverse only on a fresh opposite signal from last night. A delayed
            # close does not grant an implicit delayed entry.
            switches=sell if side==1 else buy
            if next_item(switches,stop-1,stop)==stop-1:cursor=stop-1
        assert cursor>signal
    return rows,miss


def frame_legs(rows):
    return pd.DataFrame.from_records(rows,columns=COLUMNS)
