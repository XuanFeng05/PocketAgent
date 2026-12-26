"""Local multi-timeframe direction votes, separated from trading and position sizing."""
import numpy as np
import pandas as pd
BARS = ("open","high","low","close")
WINDOWS=(5,10,20,50,100,200)
NAMES=("RSI(14)","STOCH(9,6)","STOCHRSI(14)","MACD(12,26)","ADX(14)","Williams %R(14)","CCI(14)",
       "ATR(14)","Highs/Lows(14)","Ultimate Oscillator(7,14,28)","ROC(12)","Bull/Bear Power(13)")
LIMITS=((45,55),(45,55),(45,55),(0,0),None,(-55,-45),(-50,50),None,(0,0),(50,50),(0,0),(0,0))


def ema(s,n,alpha=None):
    return s.ewm(alpha=alpha or (2/(n+1)),adjust=False,min_periods=n).mean()


def indicators(data):
    h,l,c=(data[k].astype(float) for k in ("high","low","close"))
    def ratio(x,y):
        return x/y.replace(0,np.nan)
    def within(s,n):
        lo=s.rolling(n).min()
        hi=s.rolling(n).max()
        return 100*ratio(s-lo,hi-lo)
    def channel(n):
        lo=l.rolling(n).min()
        hi=h.rolling(n).max()
        return 100*ratio(c-lo,hi-lo)
    prev=c.shift()
    delta=c.diff()
    a=ema(delta.clip(lower=0),14,1/14)
    b=ema((-delta).clip(lower=0),14,1/14)
    rsi=100*ratio(a,a+b)
    bottom=np.minimum(l,prev)
    tr=np.maximum(h,prev)-bottom
    atr=ema(tr,14,1/14)
    plus,minus=h.diff(),-l.diff()
    pdi=100*ratio(ema(plus.where((plus>minus)&(plus>0),0),14,1/14),atr)
    mdi=100*ratio(ema(minus.where((minus>plus)&(minus>0),0),14,1/14),atr)
    adx=ema(100*ratio((pdi-mdi).abs(),(pdi+mdi)),14,1/14)
    typical=(h+l+c)/3
    dev=pd.Series(np.nan,index=c.index)
    if len(c)>=14:
        roll=np.lib.stride_tricks.sliding_window_view(typical.to_numpy(),14)
        dev.iloc[13:]=np.mean(np.abs(roll-roll.mean(axis=1,keepdims=True)),axis=1)
    def ult(n):return ratio((c-bottom).rolling(n).sum(),tr.rolling(n).sum())
    values=[rsi,channel(9).rolling(6).mean(),within(rsi,14),
            c.ewm(span=12,adjust=False).mean().sub(c.ewm(span=26,adjust=False).mean()).where(c.rolling(26).count()>=26),
            adx,channel(14)-100,ratio(typical-typical.rolling(14).mean(),.015*dev),
            atr,c-(h.rolling(14).max()+l.rolling(14).min())/2,100*(4*ult(7)+2*ult(14)+ult(28))/7,
            100*(c/c.shift(12)-1),h+l-2*ema(c,13)]
    out=pd.DataFrame(dict(close=c,plus_di=pdi,minus_di=mdi,atr_ratio=ratio(atr,atr.rolling(20).mean())))
    for i,v in enumerate(values):
        out[f"v{i}"]=v
        if i==7:continue
        if i==4:
            vote=np.sign(pdi-mdi).where(v>=20,0)
        else:
            low,high=LIMITS[i]
            vote=pd.Series(np.where(v>high,1,np.where(v<low,-1,0)),index=c.index)
        out[f"t{i}"]=vote.where(v.notna())
    for k in WINDOWS:
        for kind,v in [('s',c.rolling(k).mean()),('e',ema(c,k))]:
            out[kind+str(k)]=v
            out["m"+kind+str(k)]=np.sign((c-v).where((c-v).abs()>1e-10,0)).where(v.notna())
    for label,fields in [('ta',[f"t{i}" for i in range(12) if i!=7]),
                         ('ma',[f"m{x}{w}" for w in WINDOWS for x in ("s","e")])]:
        z=out[fields]
        out[label+'_buy']=z.gt(0).sum(axis=1)
        out[label+'_sell']=z.lt(0).sum(axis=1)
        out[label+'_neutral']=z.eq(0).sum(axis=1)
        out[label+'_score']=z.mean(axis=1)
    out["total"]=(out.ta_score+out.ma_score)/2
    return out



def rounded(x):
    return round(float(x),5) if x is not None and np.isfinite(x) else None


def pivots(prev,current_open):
    o,h,l,c=(float(prev[k]) for k in BARS)
    p=(h+l+c)/3
    d=h-l
    def sym(center,gap,ref=None):
        axis=center if ref is None else ref
        return [axis-d*a for a in gap[::-1]]+[center]+[axis+d*a for a in gap]
    classic=[p-2*d,p-d,2*p-h,p,2*p-l,p+d,p+2*d]
    fib=sym(p,[.382,.618,1])
    cam=sym(p,[1.1/12,1.1/6,1.1/4],c)
    w=(h+l+2*float(current_open))/4
    wood=[l-2*(h-w),w-d,2*w-h,w,2*w-l,w+d,h+2*(w-l)]
    x=(h+l+2*c) if abs(o-c)<1e-12 else 2*h+l+c if c>o else h+2*l+c
    dem=[None,None,x/2-h,x/4,x/2-l,None,None]
    return [[rounded(v) if v is not None else None for v in row] for row in (classic,fib,cam,wood,dem)]



def frame_snapshot(d, timeframe, day_states=None, limit=150):
    """Emit one rating and the visible OHLC chart. All timestamps denote completed bars."""
    if len(d) < 2:
        return None
    v = indicators(d)
    row = v.iloc[-1]
    previous = d.iloc[-2]
    ma = [[rounded(row[f"s{k}"]), rounded(row[f"ms{k}"]),
           rounded(row[f"e{k}"]), rounded(row[f"me{k}"])] for k in WINDOWS]
    signs = [rounded(row.get(f"t{i}")) for i in range(12)]
    price = float(row.close)
    dates = d.index.strftime("%Y-%m-%d %H:%M")
    chart = d[["open","high","low","close","volume"]].copy()
    chart["ema13"] = d.close.ewm(span=13, adjust=False).mean()
    chart["ema26"] = d.close.ewm(span=26, adjust=False).mean()
    chart = chart.tail(limit)
    candles = [[dt, *map(rounded, nums)] for dt,nums in zip(dates[-len(chart):],chart.to_numpy())]
    if day_states is not None:
        for bar,state in zip(candles, day_states[-len(chart):]):
            bar.append(state)
    return {
        "name": timeframe, "asof": dates[-1], "prior": dates[-2], "first": dates[0],
        "price": rounded(price), "change": rounded(100*(price/previous.close-1)), "n": len(d),
        "values": [rounded(row[f"v{i}"]) for i in range(12)], "signs": signs,
        "di": [rounded(row.plus_di), rounded(row.minus_di)], "atr_ratio": rounded(row.atr_ratio),
        "ma": ma, "score": [rounded(row.ta_score), rounded(row.ma_score), rounded(row.total)],
        "votes": {name: [int(row[f"{name}_{k}"]) for k in ("buy","neutral","sell")] for name in ("ta","ma")},
        "pivots": pivots(previous, d.open.iloc[-1]), "candles": candles,
    }
