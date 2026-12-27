"""Exit-only event simulator. Inputs are ratios in a common adjusted price basis.

The signal, entry and elapsed-day clocks don't depend on exits. A sell is either full
or absent. No release can change another stock's notional weight or entry timestamp.
"""
from dataclasses import dataclass
from tape import np,COST,H
from rules import Rule

WHY=("第20日估值","未入场","固定止盈","固定止损","移动止盈","保本线","到期提前退出",
     "收盘止盈","收盘止损","收盘跟踪","修复超时","均线兑现","回落失守","连续破位","市场修复",
     "市场再弱","盈利转弱","放量","超买","突破后转弱","信号日均线目标","联动保护","联动兑现")
EXEC=("期末估值","开盘","盘中价位","收盘")


@dataclass
class Result:
    path:np.ndarray
    day:np.ndarray
    reason:np.ndarray
    execution:np.ndarray
    signal:np.ndarray
    locked:np.ndarray
    gap:np.ndarray
    price:np.ndarray
    residual:np.ndarray


def trigger(rule,b,i,close,high_close,high,regained,below,relieved):
    """Action decided at the close. All technical inputs stop at that close."""
    key=rule.logic
    if key=="close_sl":return close<=1-rule.threshold,8
    if key=="close_tp":return close>=1+rule.threshold,7
    if key=="close_trail":
        return (high_close>=1+rule.arm)&(close<=high_close*(1-rule.trail)),9
    if key=="timeout":return (i+1==rule.trigger)&(close*COST<=1-rule.threshold),10
    if key=="ema":return close>=b[f"ema{rule.trigger}"][i],11
    if key=="lost":return regained&(close<b[f"ema{rule.trigger}"][i]),12
    if key=="three":return below>=3,13
    if key=="market_relief":return b["B"][i+1]<rule.threshold,14
    if key=="relapse":return relieved&(b["B"][i+1]>=.20),15
    if key=="panic":return b["B"][i+1]>=b["B"][0]+.20,15
    if key in ("efi","efi13"):
        field="negative2" if key=="efi" else "negative13"
        return b[field][i]&(close*COST>1),16
    if key=="hot":return b["hot"][i]&(close*COST>1),17
    if key=="rsi":return b["rsi"][i]>=70,18
    if key=="upper":return b["upper"][i],18
    if key=="break" and i>=rule.trigger:
        lows=b["l"][i-rule.trigger:i].min(0)
        return (high>=1+rule.arm)&(lows>0)&(close<lows),19
    if key=="break":return np.zeros_like(close,dtype=bool),19
    raise KeyError(key)


def simulate(rule,b,mode="low_first",friction=0.,entry_fee=.001,exit_fee=.001,strict=False,
             peak_start=1,no_ticks=False,unlock=False,close_only=False,external=None):
    """Compare O-L-H-C vs O-H-L-C. Stops see only a previously traversed high.

    friction is extra one-sided cost on price/technical exits, never on terminal
    marks. Price-reaction triggers are active from day 2. If peak_start=1, the first
    day's observed high is available for the day-2 guard, never for a day-1 fill.
    """
    assert mode in ("low_first","high_first")
    H=b["o"].shape[0]
    assert 2<=rule.day<=H and peak_start in (1,2)
    n=len(b["active"])
    open_position=b["active"].copy()
    filled=np.zeros(n,bool)
    pending=np.zeros(n,dtype="i2")
    signal=np.zeros(n,dtype="i2")
    reason=np.where(open_position,0,1).astype("i2")
    execution=np.zeros(n,dtype="i1")
    price=np.full(n,np.nan)
    day=np.where(open_position,H,0).astype("i2")
    locked=np.zeros(n,dtype="i2")
    gap=np.zeros(n,bool)
    last_net=np.ones(n)
    path=np.ones((H,n))
    peak=np.ones(n)
    high_close=np.ones(n)
    below=np.zeros(n,dtype="i2")
    regained=np.zeros(n,bool)
    relieved=np.zeros(n,bool)
    atr=b["signal_atr"]
    threshold=1+rule.arm+rule.arm_atr*atr
    trail=bool(rule.breakeven or rule.trail_atr or (rule.trail and rule.logic!="close_trail"))
    hard=np.maximum(0.,1-rule.stop-rule.stop_atr*atr) if rule.stop or rule.stop_atr else np.zeros(n)
    if rule.logic=="mean":target=b["original_mean"].copy()
    elif rule.take or rule.take_atr:target=1+rule.take+rule.take_atr*atr
    else:target=np.full(n,np.inf)
    tp_id=20 if rule.logic=="mean" else 2
    price_rule=bool(trail or rule.take or rule.stop or rule.stop_atr or rule.take_atr or rule.logic=="mean")
    logic=rule.logic not in ("","mean")
    base_cost=(1-exit_fee)/(1+entry_fee)

    def exit_order(mask,level,cause,style,can,opening_gap=False):
        """An unfilled stop creates an irrevocable sell order for the next open."""
        wanted=mask&open_position&(pending==0)
        if not wanted.any():return
        signal[wanted]=i+1
        due=wanted&can
        hold=wanted&~can
        if hold.any():
            pending[hold]=cause if np.isscalar(cause) else cause[hold]
            locked[hold]+=1
        if not due.any():return
        reason[due]=cause if np.isscalar(cause) else cause[due]
        execution[due]=style
        day[due]=i+1
        price[due]=level[due]
        last_net[due]=price[due]*(1-exit_fee-friction)/(1+entry_fee)
        filled[due]=True
        open_position[due]=False
        if opening_gap:gap[due]=True

    def stop_level(p):
        if not trail:
            out=hard
            why=3
        else:
            if rule.breakeven:guard=np.full(n,1/base_cost)
            else:guard=p*(1-rule.trail)-atr*rule.trail_atr
            live=(p>=threshold)&(guard>hard)
            out=np.where(live,guard,hard)
            why=np.where(live,5 if rule.breakeven else 4,3)
        # Convert price thresholds to the contemporary raw-price grid, then back.
        if not no_ticks:out=np.floor(out/tick+1e-7)*tick
        return out,why

    for i in range(H):
        c=b["c"][i];o=b["o"][i];low=b["l"][i];high=b["h"][i]
        q=b["quoted"][i]&~b["blocked"][i]
        tick=b["tick"][i]
        limit=b["strict" if strict else "limit"][i]
        can_open=q&(o>limit+1e-9)
        if i>=1:
            # First resolve signals from a prior close or a blocked sale.
            waiting=open_position&(pending!=0)
            if waiting.any():
                can=can_open
                fillprice=o
                if unlock:
                    # A separate, more permissive stress: if the board reopens,
                    # use its lower limit rather than the subsequent high or close.
                    can=can_open|(q&(high>limit+1e-9))
                    fillprice=np.where(can_open,o,limit)
                sold=waiting&can
                locked[waiting&~can]+=1
                if sold.any():
                    price[sold]=fillprice[sold]
                    day[sold]=i+1
                    reason[sold]=pending[sold]
                    execution[sold]=1
                    filled[sold]=True
                    signal[sold]=np.minimum(signal[sold],i)
                    last_net[sold]=fillprice[sold]*(1-exit_fee-friction)/(1+entry_fee)
                    open_position[sold]=False
                    pending[sold]=0
            if price_rule and i+1>rule.wait:
                eligible=q&open_position&(pending==0)
                tp=target if no_ticks else np.ceil(target/tick-1e-7)*tick
                guard,why=stop_level(peak)
                hit_loss=eligible&(o<=guard+1e-10)
                hit_gain=eligible&(o>=tp-1e-10)&~hit_loss
                if not close_only:
                    if unlock and not strict:
                        # A gap already triggered at the open. A later print above the
                        # lower limit can clear the queued offer; assume only that floor.
                        released=q&(high>limit+1e-9)
                        exit_order(hit_loss,np.where(can_open,o,limit),why,1,can_open|released,True)
                    else:exit_order(hit_loss,o,why,1,can_open,True)
                    exit_order(hit_gain,o,tp_id,1,can_open,True)
                    top_before=peak if rule.previous else np.maximum(peak,o)
                    before,wb=stop_level(top_before)
                    after,wa=stop_level(peak if rule.previous else np.maximum(top_before,high))
                    if mode=="low_first":
                        exit_order(eligible&(low<=before+1e-10),before,wb,2,before>limit+1e-9)
                        exit_order(eligible&(high>=tp-1e-10),tp,tp_id,2,tp>limit+1e-9)
                        # Even after an early low, the final leg from high to close can hit.
                        exit_order(eligible&(c<=after+1e-10),after,wa,2,after>limit+1e-9)
                    else:
                        exit_order(eligible&(high>=tp-1e-10),tp,tp_id,2,tp>limit+1e-9)
                        exit_order(eligible&(low<=after+1e-10),after,wa,2,after>limit+1e-9)
                elif i+1<H:
                    # Diagnostic only. Check today's close against today's known stop,
                    # sell at the next open. No retrospective intraday fills.
                    check,why=stop_level(peak if rule.previous else np.maximum(peak,high))
                    u=eligible&(c<=check+1e-10)
                    pending[u]=why if np.isscalar(why) else why[u]
                    g=eligible&~u&(c>=tp-1e-10)
                    pending[g]=tp_id
                    signal[u|g]=i+1
            if rule.day<H and i+1==rule.day:
                exit_order(open_position,c,6,3,q&(c>limit+1e-9))
        if i+1>=peak_start:peak=np.maximum(peak,np.where(q,high,0.))
        high_close=np.maximum(high_close,np.where(q,c,0.))
        if logic and i<H-1:
            if rule.logic=="three":
                below=np.where(q,np.where(c<b["ema26"][i],below+1,0),below)
            mask,why=trigger(rule,b,i,c,high_close,peak,regained,below,relieved)
            # Market signals can queue even when the individual stock is suspended.
            informative=np.ones(n,bool) if rule.logic in ("market_relief","panic","relapse") else q
            ask=mask&open_position&informative&(pending==0)&~b["blocked"][i]
            pending[ask]=why
            signal[ask]=i+1
            if rule.logic=="lost":regained |= q&(c>=b[f"ema{rule.trigger}"][i])
            if rule.logic=="relapse":relieved|=b["B"][i+1]<.10
        if external is not None and i<H-1:
            # An index trigger can be observed even for a suspended constituent.
            due=open_position&(pending==0)&(external[i]>0)&~b["blocked"][i]
            pending[due]=external[i,due]
            signal[due]=i+1
        path[i]=np.where(open_position,b["valuation"][i]*base_cost,last_net)-1
    residual=open_position&(~q|(c<=limit+1e-9)|(pending!=0))
    price[open_position]=b["valuation"][-1,open_position]
    close_mark=open_position&~residual
    execution[close_mark]=3
    reason[close_mark]=0
    assert np.all(day[filled]>=2) and not (filled&open_position).any()
    assert np.isfinite(path).all() and np.all(path>=-1.00000001)
    return Result(path,day,reason,execution,signal,locked,gap,price,residual)
