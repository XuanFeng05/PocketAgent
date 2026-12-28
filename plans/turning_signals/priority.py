"""One additional close-only priority condition. Full alerts and endpoints stay unchanged."""
from turns import *
from direction import forward,forward_stats,isolated
from pairing import load_sets,combined,bounds,PERIODS
from landmarks import Frame


def pool(q,sets,side,era):
    z,d=combined(*(q.restrict(a,era) for a in sets["balanced"]))
    i,j=bounds(z,d,q.T)
    rank=np.arange(len(z))-np.repeat(i,j-i+1)+1
    x=z[d==side];idx=int(side<0)
    f=q.f.reshape(-1)[x]
    bar=q.flat[x];first=rank[d==side]==1
    band=np.load(OUT/"ranges.npy",mmap_mode="r").reshape(-1,2)[x]
    lo,hi=band.T.astype(float)
    spread=hi-lo
    where=np.divide(bar["cl"]-lo,spread,out=np.zeros_like(lo)+.5,where=spread>1.e-7)
    if side<0:where=1.-where
    order=pd.Series(side*bar["cl"])
    record=order.groupby(first.cumsum(),sort=False).cummin().shift().to_numpy()
    late=(~first)&(order.to_numpy()<record)
    p=-side*f["d"];v=-side*f["z"]
    market=(q.tape.cal.gate if side>0 else ~q.tape.cal.hot).to_numpy()[x%q.T]
    vol=(f["mask"]&UPVOL)>0
    base=np.isin(x,sets["original"][idx]);short=np.isin(x,sets["extra"][idx])
    rules={
        "raw":("原始提示",base),"all":("原始加两层补报",x>=0),
        "bias15":("偏离至少 15%",p>=.15),"bias20":("偏离至少 20%",p>=.20),
        "atr3":("偏离至少 3 ATR",v>=3),"atr4":("偏离至少 4 ATR",v>=4),
        "tail":("偏离 15% 或 4 ATR",(p>=.15)|(v>=4)),
        "fast5":("近 5 日单向 10%",-side*f["r5"]>=.10),
        "move":("单日单向 5%",-side*f["move"]>=.05),
        "rsi":("RSI14 低至 25 或高至 75",(f["rsi"]<=25 if side>0 else f["rsi"]>=75)),
        "turn":("当日反向收盘",side*f["move"]>0),"candle":("反向实体",side*(bar["cl"]-bar["op"])>0),
        "recover":("收回半根振幅",(where>=.50)&(spread>1.e-7)),
        "pressure":("收在极端四分之一处",where<=.25),
        "dull":("量比低于 1",f["vol"]<1.),"active":("量比至少 1.5",f["vol"]>=1.5),
        "volume":("保留原始量能特征",~vol if side>0 else vol),
        "market":("双重超跌" if side>0 else "未双重过热",market),
        "no_local":("原始或延长补报",~short),"local":("原始或短期补报",base|short),
        "first":("每串第一次",first),"repeat":("每串第二次以后",~first),
        "record":("每串首条或新极值",first|late)}
    return {k:(name,x[mask]) for k,(name,mask) in rules.items()}


def evaluate(q,f,barrier,source,side,period):
    n=20 if side==1 else 60
    out=[]
    for key,(name,x) in source.items():
        z=q.restrict(x,period)
        a,_=forward(q,barrier,z,side,n,q.span(period)[1])
        result=f.score(z)
        if a.empty:continue
        new=forward_stats(a)
        out.append(dict(key=key,name=name,side=side,period=period,horizon=n,alerts=result["n"],
                hits=result["hits"],per100=result["yield100"],precision=result["precision"],**new))
    return pd.DataFrame(out)


def choose(f):
    base=f[f.key=="raw"].iloc[0]
    pick=f.copy()
    pick["fits"]=(f.n>=.40*base.n)&(f.n<=1.25*base.n)&(f.dates>=.50*base.dates)&(
        f.hits>=.50*base.hits)&(f.per100>=.95*base.per100)
    pick["returns"]=(f.win>=base.win)&(f.net>=base.net+.005)&(f.date_net>=.90*base.date_net)
    pick["selected"]=pick.fits&pick.returns&~pick.key.isin(["raw","all"])
    possible=pick[pick.selected].sort_values(["hits","date_net","key"],ascending=[False,False,True])
    return (None if possible.empty else possible.key.iloc[0]),pick


def train():
    q=Study();sets=load_sets(True,True,True);barrier=isolated(q)
    lock={};rows=[]
    for side in [1,-1]:
        source=pool(q,sets,side,"early")
        a=evaluate(q,Frame(q,"early",side),barrier,source,side,"early")
        lock[SIDES[side]],result=choose(a)
        rows.append(result)
        print(result[result.selected|result.key.isin(["raw","all"])][
            "key side n hits dates net win date_net per100 selected".split()].round(4).to_string(index=False),flush=True)
    save(pd.concat(rows,ignore_index=True),"priority_training")
    doc("priority_lock",lock);print(lock,flush=True)


if __name__=="__main__":train()
