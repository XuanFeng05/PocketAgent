"""Candidate sets from today's cross-section and up to five preceding market sessions.

All membership code is independent of future opening prices, holdings and buy dates.
"""
from core import np, pd, LABELS, bit, shock, tradable, save
from dataclasses import dataclass

PRIMARY="mirror"
RECIP="inverse"
GATES=("dual","premium","atr","any","inverse","inverse_any","first","fade")
FEATURES=["valid","ordinary","prem","strong","pool","mirror","inverse","extreme_vol",
          "climax","high_weak","wide_high","wide_low","trend_mirror","iv99"]
FIRST={"mirror":"方向镜像","inverse":"倒数图镜像"}
# Candidates for free-standing stock screens. Ranking is locked before checking later eras.
MIN_ROWS=5000
MIN_DAYS=700


def take(score,ok,frac=.2,ascending=False,offset=0):
    ids=np.flatnonzero(ok)
    keys=score[ids] if ascending else -score[ids]
    ordered=ids[np.argsort(keys,kind="stable")]
    keep=np.zeros_like(ok)
    i=int(np.ceil(len(ids)*offset/5))
    j=int(np.ceil(len(ids)*(offset+1)/5)) if offset else int(np.ceil(len(ids)*frac))
    keep[ordered[i:j]]=True
    return keep


def history(m,t,ids):
    # Exclude the signal day itself. Suspensions cannot create apparent new highs.
    today=m.bar[t,ids]
    if not t:return np.zeros(len(ids),bool),np.zeros(len(ids),bool),np.zeros(len(ids),bool)
    prev=m.bar[t-1,ids]
    r=m.bar[max(0,t-5):t,ids]
    hot=bit(r,21)|bit(r,29)
    return hot.any(axis=0), (prev["valid"]>0)&(today["c"]<prev["l"]), (hot & shock(r)).any(axis=0)


def build(m,t,inv,ids=None,include_factors=True,definitions=False):
    if ids is None:ids=np.flatnonzero(m.bar[t]["valid"])
    x=m.bar[t,ids]
    y=inv[t,ids]
    assert (x["valid"]>0).all() and (y["valid"]>0).all()
    n=len(x)
    on=np.ones(n,bool)
    flags=np.unpackbits(x["flags"],axis=1,count=100,bitorder="little").astype(bool).T
    flipped=np.unpackbits(y["flags"],axis=1,count=100,bitorder="little").astype(bool).T
    p,a=flags[21],flags[29]
    ip,ia=flipped[22],flipped[30]
    d,z=x["d"],x["z"]
    vol=x["vol"]
    raw=tradable(x)
    burst=shock(x)
    ordinary=raw&~burst
    pool=p&ordinary
    iso=ip&ordinary
    price_up=x["move"]>0
    price_down=x["move"]<0
    last_top=flags[93]
    last_bottom=flags[94]
    weak=x["c"]<(x["l"]+x["h"])*.5
    recent,breakdown,recent_burst=history(m,t,ids)
    rise=(p|a)
    strong=rise&raw
    spike=raw&burst
    hv=flags[86]
    turn=flags[34]|flags[38]
    hit=take(d,pool)
    nh=t>=1
    indicator=dict(n=n,b=p.mean(),a=a.mean(),ib=ip.mean(),ia=ia.mean(),
                   peak=(p&a).mean(),spike=burst.mean(),rise=price_up.mean(),
                   normal=int(ordinary.sum()),over=int(pool.sum()),extreme=int((p&spike).sum()))
    rule={
      "valid":("市场","当日所有有效股票",on),
      "liquid":("普通条件","满足股价与成交额",raw),
      "ordinary":("普通条件","满足股价与成交额，剔除异常量",ordinary),
      "prem":("方向镜像","高于 EMA26 至少 10%",p),
      "strong":("方向镜像","高于 EMA26 至少 3 ATR",a),
      "both":("方向镜像","本股同时满足两种超涨",p&a),
      "pool":("方向镜像","正常量且可交易的溢价股",pool),
      "mirror":("方向镜像","正常量溢价最高的 20%",hit),
      "low_rank":("方向镜像","正常量溢价最低的 20%",take(d,pool,ascending=True)),
      "second":("方向镜像","正常量溢价第二组",take(d,pool,offset=1)),
      "third":("方向镜像","正常量溢价第三组",take(d,pool,offset=2)),
      "fourth":("方向镜像","正常量溢价第四组",take(d,pool,offset=3)),
      "fifth":("方向镜像","正常量溢价第五组",take(d,pool,offset=4)),
      "inverse_pool":("倒数图镜像","倒数图的正常量折价股",iso),
      "inverse":("倒数图镜像","倒数图按原规则取折价最深 20%",take(y["d"],iso,ascending=True)),
      "all_rank":("横向排序","溢价最高 20%，含异常量",take(d,p&raw)),
      "rank_z":("横向排序","按 ATR 偏离度最高 20%",take(z,pool)),
      "rank5":("横向排序","按 5 日涨幅最高 20%",take(x["r5"],pool)),
      "rank20":("横向排序","按 20 日涨幅最高 20%",take(x["r20"],pool)),
      "rich":("超涨程度","正常量溢价至少 15%",pool&(d>=.15)),
      "gap20":("超涨程度","正常量溢价至少 20%",pool&(d>=.20)),
      "over70":("超涨程度","正常量溢价且 RSI 至少 70",pool&(x["rsi"]>=70)),
      "up_three":("超涨程度","正常量溢价且连涨三天",pool&flags[95]),
      "above_boll":("超涨程度","正常量溢价且触及布林上轨",pool&flags[72]),
      "atr_clean":("超涨程度","正常量且高于均线 3 ATR",a&ordinary),
      "fast":("超涨程度","正常量溢价且 5 日涨超 10%",pool&(x["r5"]>.10)),
      "rsi80":("超涨程度","满足基础流动性且 RSI 至少 80",raw&flags[57]),
      "extended_trend":("超涨程度","周双均线上升且超涨",strong&flags[0]),
      "against_trend":("超涨程度","周双均线下降且超涨",strong&flags[1]),
      "dry":("量价","正常量溢价且成交缩量",pool&(vol<1)),
      "extreme_vol":("量价","成交量创 60 日新高或达到 3 倍",spike),
      "record":("量价","满足基础流动性且量创 60 日新高",raw&hv),
      "record_up":("量价","上涨且量创 60 日新高",raw&hv&price_up),
      "record_down":("量价","下跌且量创 60 日新高",raw&hv&price_down),
      "triple_vol":("量价","成交量达到此前 20 日均量 3 倍",raw&(vol>=3)),
      "climax":("量价","溢价至少 10% 且异常放量",spike&p),
      "climax_q":("量价","异常量组内溢价最高 20%",take(d,spike&p)),
      "surge":("量价","超涨且异常放量",strong&burst),
      "calm":("量价","超涨且没有异常放量",strong&~burst),
      "high_weak":("量价","超涨、异常放量、收在下半区",strong&burst&weak),
      "high_firm":("量价","超涨、异常放量、收在上半区",strong&burst&~weak),
      "record_weak":("量价","量创新高且收在下半区",raw&hv&weak),
      "record_firm":("量价","量创新高且收在上半区",raw&hv&~weak),
      "wide_low":("量价","异常放量且收在下半区",spike&weak),
      "wide_high":("量价","异常放量且收在上半区",spike&~weak),
      "wick":("量价","异常放量且长上影",spike&flags[89]),
      "wick_high":("量价","超涨时出现长上影",strong&flags[89]),
      "stall":("量价","异常放量且涨跌在 2% 内",spike&(np.abs(x["move"])<.02)),
      "near_low":("量价","异常放量且收在底部 10%",spike&last_bottom),
      "near_high":("量价","异常放量且收在顶部 10%",spike&last_top),
      "weak_roll":("价量转弱","异常量且 EFI2 由正转负",spike&flags[38]),
      "efi_top":("价量转弱","异常量且 EFI2 创 60 日新高",spike&flags[39]),
      "efi_fall":("价量转弱","正常量溢价且 EFI2 正值回落",pool&flags[34]),
      "reversal":("价量转弱","超涨后收跌",strong&price_down),
      "recent":("超涨回落","前 5 日曾经超涨",raw&recent),
      "recent_fall":("超涨回落","前 5 日超涨后今日收跌",raw&recent&price_down),
      "recent_break":("超涨回落","前 5 日超涨后收破昨日低点",raw&recent&breakdown),
      "recent_shock":("超涨回落","前 5 日超涨后今日异常放量",raw&recent&burst),
      "recent_two":("超涨回落","前 5 日超涨且今日放量跌破昨日低点",raw&recent&burst&breakdown),
      "recent_efi":("超涨回落","前 5 日超涨后 EFI2 转弱",raw&recent&turn),
      "recent_boll":("超涨回落","前 5 日超涨后跌回布林上轨内",raw&recent&flags[77]),
      "recent_rsi":("超涨回落","前 5 日超涨后 RSI 下穿 70",raw&recent&flags[59]),
      "recent_macd":("超涨回落","前 5 日超涨后 MACD 死叉",raw&recent&flags[65]),
      "failed":("超涨回落","前 5 日异常量超涨后跌破昨日低点",raw&recent_burst&breakdown),
      "lost26":("趋势","收盘下破 EMA26",raw&flags[13]),
      "trend_break":("趋势","周双均线下降、空头排列、收破昨日低点",raw&flags[1]&flags[9]&breakdown),
      "trend_rally":("趋势","周双均线下降且日线反弹入均线带",raw&flags[1]&flags[7]&flags[14]&price_up),
      "trend_mirror":("趋势","倒数图重算原页面交易触发，加流动性",raw&flipped[99]),
      "cross":("趋势","周双均线下降且日均线死叉",raw&flags[1]&flags[11])
    }
    if include_factors:
        # 99 raw states, 100 fully recomputed inversions. All evaluated as bearish signals.
        for i,(family,label) in enumerate(LABELS):
            if i<99:rule[f"raw{i:02}"]=("原图 · "+family,label,flags[i])
            rule[f"iv{i:02}"]=("倒数 · "+family,"倒数图 · "+label,flipped[i])
    if definitions:
        return pd.DataFrame([dict(key=k,family=g,label=l) for k,(g,l,_) in rule.items()])
    return indicator,{k:v for k,(_,_,v) in rule.items()}


def gates(clock):
    p=clock.b.to_numpy()>=.20
    a=clock.a.to_numpy()>=.10
    hot=p&a
    return dict(dual=hot,premium=p,atr=a,any=np.ones(len(p),bool),
                inverse=(clock.ib.to_numpy()>=.20)&(clock.ia.to_numpy()>=.10),
                inverse_any=np.ones(len(p),bool),first=hot&~np.r_[False,hot[:-1]],
                fade=~hot&np.r_[False,hot[:-1]])
