"""All candidate alerts use current and earlier bars. No reference-pivot data are imported."""
from turns import *
from collections import defaultdict


def past(a,k):
    v=np.lib.stride_tricks.sliding_window_view(a,k,axis=1)
    return np.pad(v.min(axis=2)[:,:-1],((0,0),(k,0)),constant_values=np.nan)


def lag(a,n=1):
    y=np.roll(a,n,axis=1)
    y[:,:n]=False if a.dtype==bool else np.nan
    return y


def recent(condition,k):
    """True if at least one observation in the last k sessions including today."""
    index=np.arange(condition.shape[1])
    return np.maximum.accumulate(np.where(condition,index,-9999),axis=1)>index-k


def throttle(z,T,gap,maximum=3,window=20):
    """Causal first eligible date; obey both spacing and per-symbol rolling cap."""
    if gap==1 and maximum==0:return z
    place=np.empty(len(z),dtype="i4")
    n=0
    for val in z.tolist():
        if n and val-last<window and val//T==prev:
            if val-last<gap:continue
            if maximum and n>=maximum and val-int(place[n-maximum])<window and int(place[n-maximum])//T==prev:continue
        place[n]=val
        n+=1;last=val;prev=val//T
    return place[:n].copy()


def emit(q,side,begin,end):
    """Mirror the direction of price pressure; always use signal-close data."""
    v=q.bars[begin:end]
    f=q.f[begin:end]
    mask=f["mask"].copy()
    good=(mask&ELIG)>0
    quoted=(v["flag"]&VALID)>0
    c=np.where(quoted,v["cl"],np.nan)
    signed=np.where(quoted,side*c,np.inf)
    price=past(signed,20)
    near5=past(signed,5)
    d=-side*f["d"]
    z=-side*f["z"]
    rsi=f["rsi"] if side==1 else 100-f["rsi"]
    def test(i,j):return (mask&(i if side==1 else j))>0
    shock=(mask&UPVOL)>0
    hot= test(LOW10,HIGH10)
    extreme=test(LOWATR,HIGHATR)
    gate=(q.tape.cal.gate if side==1 else q.tape.cal.hot).to_numpy()[None,:]
    old=(v["signal"]&(LONG if side==1 else SHORT))>0
    spill=(mask&DRY)!=0
    alignment=(~shock if side==1 else shock)
    wick=test(WICKDOWN,WICKUP)
    turn=test(POS,NEG)
    turn2=(side*f["move"]>0)
    efi=test(EFIUP,EFIDOWN)
    boll=test(BOLLDOWN,BOLLUP)
    close_side=test(BOTTOM,TOP)
    three=test(FALL3,RISE3)
    stretched=(d>=.05)|(z>=2)
    far=hot|extreme
    tail=(d>=.15)|(z>=4)
    new=(signed<price)
    new5=(signed<near5)
    prior_new=lag(new)
    prior3=recent(prior_new,3)
    with np.errstate(invalid="ignore"):
        recoil=(signed-price)/np.where(quoted,c,1.)
    new&=np.isfinite(price)
    new5&=np.isfinite(near5)
    near=quoted&(recoil<=.03)
    touch=quoted&(recoil<=np.maximum(f["atr"],.01))
    fast=(-side*f["r5"]>=.10)
    move=-side*f["move"]
    opposed=turn2|wick|efi
    recent_extended=recent(far&((mask&BASIC)>0),5)
    timely=prior3&turn2
    pullback=prior3&near&opposed
    score=((hot|extreme).astype(int)+new+fast+(rsi<=25)+three+alignment)
    loc="低" if side==1 else "高"
    direction="回升" if side==1 else "回落"
    origin="双重超跌买点" if side==1 else "异常量超涨卖点"
    out={}
    def add(key,label,m,group="位置"):
        # Symmetric polarity rule prevents any sell/buy conflict at one close.
        active=m&good&(d>0)
        out[key]=(label,group,np.flatnonzero(active).astype("i4")+begin*q.T)
    add("original",origin,old,"原始")
    if side==1:
        local=np.load(PAIR/"local.npy",mmap_mode="r")[begin:end]
    else:local=(v["signal"]&NORMAL)!=0
    add("local","无大盘门槛的正常量极端组",local,"原始")
    add("broad","原市场筛选后保留全部偏离股",gate&hot&alignment,"原始")
    add("over10","相对 EMA26 偏离 10%",hot)
    add("over15","相对 EMA26 偏离 15%",d>=.15)
    add("over20","相对 EMA26 偏离 20%",d>=.20)
    add("atr3","偏离至少 3 ATR",extreme)
    add("rsi30","RSI 进入极值区",rsi<=30)
    add("rsi20","RSI 极端区间",rsi<=20)
    add("far","偏离 10% 或 3 ATR",far)
    add("both","偏离 10% 且达 3 ATR",hot&extreme)
    add("far_pace","极端偏离且 5 日单向走出 10%",far&fast)
    add("far_3","极端偏离且连续 3 日同向",far&three)
    add("far_spike","极端偏离且异常放量",far&shock,"量价")
    add("far_calm","极端偏离且无异常量",far&~shock,"量价")
    add("unusual","偏离 5% 或 2 ATR 且量创 60 日新高",stretched&((mask&NEWVOL)>0),"量价")
    add("disperse","偏离 15% 或 4 ATR",tail)
    for k in (2,3,4,5):
        add("votes"+str(k),f"偏离、动量、量能等六项至少 {k} 项",stretched&(score>=k),"共振")
    for a,key,label in [(new,"new","收盘创 20 日新"+loc),(near,"near","收盘距此前 20 日极值 ≤3%"),
                         (touch,"touch","距此前 20 日极值 ≤1 ATR"),(new5,"new5","收盘创 5 日新"+loc)]:
        for k,n,t in [("m","偏离 5% 或 2 ATR",stretched),("f","偏离 10% 或 3 ATR",far),
                      ("d","偏离 10%",hot),("q","偏离 15% 或 4 ATR",tail),
                      ("r","RSI 位于极值区",rsi<=30)]:
            add(key+"_"+k,label+"，"+n,a&t,"创新高低")
    for name,note,t in [
        ("shock","异常量",shock),("vol","放量 1.5 倍",f["vol"]>=1.5),
        ("quiet","普通量",~shock),("streak","连续三日",three),
        ("sideline","收在振幅边缘",close_side),("pace","近 5 日单向 10%",fast),
        ("big","单日单向 5%",move>=.05),("extreme","单日单向 7%",move>=.07),
        ("rs","RSI 极端区",rsi<=25),("calm","量比小于 1",spill)]:
        add("latest_"+name,"收盘创 20 日新"+loc+"，"+note,new&stretched&t,"量价与位置")
    for name,note,t in [
        ("move","收盘反向",turn2),("wick","长影线",wick),("candle","实体反向",turn),
        ("efi","EFI2 转向",efi),("either","收盘、影线或 EFI 转向",opposed),
        ("touch","反向仍距极值 1 ATR 内",turn2&touch),("near","反向且离极值 ≤3%",turn2&near),
        ("one","前日创新极值，今天反向",prior_new&turn2),
        ("calm","反向缩量",turn2&spill),("vol","反向放量",turn2&(f["vol"]>=1.5))]:
        add("turn_"+name,"近 3 天曾创 20 日极值，"+note,prior3&t,"转折")
        add("strong_"+name,"近日曾大幅偏离并创新极值，"+note,prior3&t&recent_extended,"转折")
    add("rsi_back","RSI 脱离超买超卖区",test(RSIUP,RSIDOWN),"转折")
    add("band_back","布林带外收回",boll,"转折")
    add("return_extreme","大幅偏离后靠近前极值且反向",pullback&recent_extended,"转折")
    add("sharp","前日创新极值且今日有反转信号",prior_new&opposed&stretched,"转折")
    add("legacy_plus","原提示或随后 5 日内反向",old|(recent(lag(old),5)&turn2),"重报")
    add("legacy_price","原提示或 10 日内再创新极值",old|(recent(lag(old),10)&new),"重报")
    add("legacy_combo","原提示后新极值或回转",old|(recent(lag(old),10)&(new|timely)),"重报")
    add("v_extend","大幅偏离创新极值或随后转向",(new&far)|(recent(lag(new&far),3)&turn2),"重报")
    add("v_early","创新极值或次日反转",(new&stretched)|(lag(new&stretched)&turn2),"重报")
    add("v_late","首日超涨跌 5% 且创新极值或随后的转向",(new&(move>=.05))|(recent(lag(new&(move>=.05)),3)&turn2),"重报")
    add("v_rsi","RSI 进入极值并创 20 日新"+loc+"，或次日"+direction,(new&(rsi<=30))|(lag(new&(rsi<=30))&turn2),"重报")
    add("v_fast","此前 5 日快速偏离且创新极值，或次日"+direction,(new&fast)|(lag(new&fast)&turn2),"重报")
    return out


def all_rules(q,side):
    buf=defaultdict(list);labels={}
    for j in range(0,q.S,72):
        for k,(title,g,idx) in emit(q,side,j,min(q.S,j+72)).items():
            labels[k]=(title,g);buf[k].append(idx)
    x={k:np.concatenate(v) for k,v in buf.items()}
    assert np.array_equal(x["original"],q.signal(side))
    for k,v in x.items():assert (np.diff(v)>0).all() and v.dtype==np.int32
    np.savez(OUT/(SIDES[side]+"_raw.npz"),**x)
    save(pd.DataFrame([dict(key=k,title=labels[k][0],kind=labels[k][1],count=len(v)) for k,v in x.items()]),
         SIDES[side]+"_options")
    print(side,"families",len(x),"stored",sum(map(len,x.values())),flush=True)


if __name__=="__main__":
    q=Study()
    for side in [1,-1]:all_rules(q,side)
