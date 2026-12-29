"""Fixed, individual daily states. No future returns used in construction."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"plans/entry_study"))
from triggers import (inputs, library, daily_signals, closed_periods, FIELDS, _parquet,
                      np, pd, ProcessPoolExecutor, WALLET)
from feature_layer.technical_snapshot import ema

OUT=WALLET.parent/"factor_entries_20261127"


def states(d,s):
    c,o,h,l,v=(d[k] for k in ("close","open","high","low","volume"))
    prev=c.shift()
    dx=c.diff()
    def ratio(x,y): return x/y.replace(0,np.nan)
    def up(x,k=0): return (x>k)&(x.shift()<=k)
    def down(x,k=0): return (x<k)&(x.shift()>=k)
    items=[]
    def add(group,label,test):
        items.append((group,label,np.asarray(test,dtype=bool)))
    def pair(group,label1,label2,t1,t2):
        add(group,label1,t1)
        add(group,label2,t2)
    e,f=s.ema13,s.ema26
    pair("周线 EMA","周双 EMA 同升","周双 EMA 同降",s.week_up,s.week_down)
    pair("周线 EMA","周 EMA13 上升","周 EMA13 下降",s.week13>0,s.week13<0)
    pair("周线 EMA","周 EMA26 上升","周 EMA26 下降",s.week26>0,s.week26<0)
    pair("日线 EMA","EMA13 高于 EMA26","EMA13 低于 EMA26",e>f,e<f)
    pair("日线 EMA","多头排列 C > 13 > 26","空头排列 C < 13 < 26",(c>e)&(e>f),(c<e)&(e<f))
    pair("日线 EMA","双 EMA 金叉","双 EMA 死叉",up(e-f),down(e-f))
    pair("日线 EMA","收盘上穿 EMA26","收盘下穿 EMA26",up(c-f),down(c-f))
    add("日线 EMA","收盘在双 EMA 之间",c.between(np.minimum(e,f),np.maximum(e,f)))
    for g,q,bins,unit in [
        ("乖离率",100*(c/f-1),[0,2,5,10],"%"),
        ("ATR 通道",(c-f)/s.atr,[0,1,2,3]," ATR")]:
        for a,b in zip(bins,bins[1:]):
            pair(g,f"高于 EMA26 {a}~{b}{unit}",f"低于 EMA26 {a}~{b}{unit}",
                 (q>=a)&(q<b),(q< -a)&(q>= -b))
        a=bins[-1]
        pair(g,f"高于 EMA26 ≥{a}{unit}",f"低于 EMA26 >{a}{unit}",q>=a,q< -a)
    for k,x in [("EFI2",s.efi2),("EFI13",s.efi13)]:
        delta=x.diff()
        pair(k,"正值","负值",x>0,x<0)
        pair(k,"负值回升","正值回落",(x<0)&(delta>0),(x>0)&(delta<0))
        pair(k,"正值继续走强","负值继续走弱",(x>0)&(delta>0),(x<0)&(delta<0))
        pair(k,"上穿零轴","下穿零轴",up(x),down(x))
        pair(k,"创 60 日新高","创 60 日新低",x>x.shift().rolling(59).max(),x<x.shift().rolling(59).min())
    a=ema(dx.clip(lower=0),14,1/14)
    b=ema((-dx).clip(lower=0),14,1/14)
    r=100*ratio(a,a+b)
    for a,b in [(0,20),(20,30),(30,45),(45,55),(55,70),(70,80),(80,101)]:
        add("RSI14",f"RSI {a}~{b}" if b<101 else "RSI ≥80",(r>=a)&(r<b))
    pair("RSI14","回升上穿 30","回落下穿 70",up(r,30),down(r,70))
    pair("RSI14","超卖区回升","超买区回落",(r<30)&(r.diff()>0),(r>70)&(r.diff()<0))
    dif=c.ewm(span=12,adjust=False).mean()-c.ewm(span=26,adjust=False).mean()
    hist=dif-dif.ewm(span=9,adjust=False).mean()
    pair("MACD","DIF 零轴以上","DIF 零轴以下",dif>0,dif<0)
    pair("MACD","金叉","死叉",up(hist),down(hist))
    pair("MACD","DIF 上穿零轴","DIF 下穿零轴",up(dif),down(dif))
    pair("MACD","绿柱缩短","红柱缩短",(hist<0)&(hist.diff()>0),(hist>0)&(hist.diff()<0))
    pair("MACD","红柱放大","绿柱放大",(hist>0)&(hist.diff()>0),(hist<0)&(hist.diff()<0))
    m=c.rolling(20).mean()
    dev=c.rolling(20).std(ddof=0)
    top,bot=m+2*dev,m-2*dev
    width=4*dev/m
    pair("布林线","触及上轨","触及下轨",h>=top,l<=bot)
    pair("布林线","收盘突破上轨","收盘跌破下轨",up(c-top),down(c-bot))
    pair("布林线","下轨外收回","上轨外跌回",up(c-bot),down(c-top))
    pair("布林线","带宽创 60 日新高","带宽创 60 日新低",
         width>width.shift().rolling(59).max(),width<width.shift().rolling(59).min())
    vol=ratio(v,v.shift().rolling(20).mean())
    for desc,mask in [("缩量 ≤0.5 倍",vol<=.5),("放量 ≥1.5 倍",vol>=1.5),("极端 ≥3 倍",vol>=3)]:
        pair("成交量",desc+"上涨",desc+"下跌",mask&(dx>0),mask&(dx<0))
    pair("成交量","成交量创 60 日新高","成交量创 60 日新低",
         v>v.shift().rolling(59).max(),v<v.shift().rolling(59).min())
    rng=h-l
    pair("K 线","长下影 ≥50%","长上影 ≥50%",np.minimum(c,o)-l>=.5*rng,h-np.maximum(c,o)>=.5*rng)
    pair("K 线","大阳实体 ≥70%","大阴实体 ≥70%",c-o>=.7*rng,o-c>=.7*rng)
    add("K 线","小实体 ≤10%",abs(c-o)<=.1*rng)
    pair("K 线","收在日内顶部 10%","收在日内底部 10%",h-c<=.1*rng,c-l<=.1*rng)
    for n in (3,5):
        pair("K 线",f"连续上涨 {n} 日",f"连续下跌 {n} 日",
             (dx>0).rolling(n).sum()==n,(dx<0).rolling(n).sum()==n)
    add("基准","原页面买入信号",s.signal=="buy")
    labels=[(g,t) for g,t,_ in items]
    assert len(labels)==len(set(labels))
    return labels,np.column_stack([x for _,_,x in items])&s.eligible.to_numpy()[:,None]


def build(d):
    d=d.copy()
    d.index+=pd.Timedelta(hours=15)
    s=daily_signals(d,closed_periods(d,library().calendar,"W-FRI"))
    return states(d,s)


def batch(args):
    start,end,labels=args
    a,b=library().panels
    dates=b.dates
    result=np.zeros((end-start,len(dates),(len(labels)+7)//8),dtype="u1")
    def write(j,d,lo):
        if d.empty or d.index[-1]<lo:return
        ix=dates.get_indexer(d.index)
        take=(ix>=0)&(d.index>=lo)
        tags,z=build(d)
        assert labels==tags
        result[j-start,ix[take]]=np.packbits(z[take],axis=1,bitorder="little")
    for j,sym in enumerate(list(a.ids)[start:end],start):
        p=b if a.arr["flags"][j,-len(dates)]==2 else a
        valid=p.arr["volume"][j]>0
        d=pd.DataFrame({k:p.arr[k][j,valid] for k in FIELDS},index=p.dates[valid])
        write(j,d,dates[0])
        alt=library().fallback.get(sym)
        if alt and alt.with_name("daily_none.parquet").exists():
            blocked=np.flatnonzero(p.arr["flags"][j,-len(dates):]==2)
            if len(blocked) and blocked[0]+1<len(dates):
                d=_parquet(alt)
                write(j,d[d.volume>0],dates[blocked[0]+1])
    return start,result


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    names,dates,bars=inputs()
    a,b=library().panels
    assert list(a.ids)==list(b.ids)==names and b.dates.equals(dates)
    labels,_=build(a.day(names[0],dates[-1]))
    frame=pd.DataFrame(labels,columns=["family","state"])
    print(frame.groupby("family").size(),len(labels),flush=True)
    frame.to_csv(OUT/"labels.csv",index_label="id",encoding="utf-8-sig")
    arr=np.lib.format.open_memmap(OUT/"states.npy",mode="w+",dtype="u1",
                                 shape=(*bars.shape[:2],(len(labels)+7)//8))
    with ProcessPoolExecutor(4) as pool:
        tasks=[(i,min(i+32,len(names)),labels) for i in range(0,len(names),32)]
        for i,block in pool.map(batch,tasks):
            arr[i:i+len(block)]=block
            if i%512==0: print(i,flush=True)
    arr.flush()
    k=len(labels)-1
    assert np.array_equal((arr[:,:,k//8]&(1<<(k%8)))>0,bars[:,:,5]==1)
    print("Original signals verified",flush=True)


if __name__ == "__main__":
    from app_layer.research_storage import study_command

    with study_command(OUT):
        main()
