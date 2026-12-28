"""Trailing market breadth and cross-sectional technical ranks from the local universe."""
from increment_data import *


def series(q):
    raw=pd.read_csv(SOURCE/"calendar.csv",float_precision="round_trip")
    assert np.array_equal(raw.date,q.days)
    count=np.zeros((9,q.T),float);ranks={}
    for s in range(0,q.S,48):
        part=q.bars[s:s+48]
        valid=(part["flag"]&VALID)!=0
        c=pd.DataFrame(np.where(valid,part["cl"],np.nan).T)
        good=c.notna()
        for n,pos in [(20,0),(50,2),(200,4)]:
            ma=c.rolling(n,min_periods=int(.9*n)).mean()
            count[pos]+=(c>ma).sum(axis=1).to_numpy()
            count[pos+1]+=(good&ma.notna()).sum(axis=1).to_numpy()
        win=c.rolling(250,min_periods=200)
        hi=win.max();lo=win.min()
        no_break=pd.DataFrame(((part["flag"]&BLOCK)>0).T).rolling(250,min_periods=250).sum()==0
        ok=good&hi.notna()&lo.notna()&no_break
        count[6]+=((c>=hi)&ok).sum(axis=1).to_numpy()
        count[7]+=((c<=lo)&ok).sum(axis=1).to_numpy()
        count[8]+=ok.sum(axis=1).to_numpy()
    for k,n in enumerate([20,50,200]):
        raw["above"+str(n)]=safe(count[2*k],count[2*k+1])
    nh,nl,n=count[-3:]
    raw["hi"]=safe(nh,n);raw["lo"]=safe(nl,n);raw["net"]=raw.hi-raw.lo
    raw["hl10"]=pd.Series(safe(nh,nh+nl)).rolling(10).mean()
    raw["count250"]=n
    raw["gate"]=q.tape.cal.gate.to_numpy()
    raw["hot"]=q.tape.cal.hot.to_numpy()
    return raw


def market(lib,f):
    t=lib.x.t
    def mark(name,desc,a,known=None):
        lib.add("market_"+name,"市场环境",desc,np.asarray(a)[t],
              None if known is None else np.asarray(known)[t],src="择时",market=True)
    for title,k,v in [("双重超跌","dual",f.gate),("双重过热","hot",f.hot),
         ("超跌股票占比 ≥ 20%","discount",f.b>=.20),("下偏 3 ATR 占比 ≥ 10%","atr",f.a>=.10),
         ("RSI 低于 30 占比 ≥ 20%","rsi",f.r>=.20),("EMA26 下方股票 ≥ 80%","down",f.below>=.8),
         ("上涨股票 ≤ 10%","low",f.inc<=.1),("上涨股票 ≥ 80%","high",f.inc>=.8),
         ("个股平均涨跌幅 ≤ −3%","panic",f.ret<=-.03),("跌幅 ≥ 5% 股票占比 ≥ 20%","bigloss",f.panic>=.20),
         ("收盘位于当日振幅上半区的股票过半","finish",f.strength>=.50)]:
        mark(k,title,v)
    lag=f.gate.shift(1,fill_value=False)
    mark("back","双重超跌后首日解除",~f.gate&lag)
    mark("still","连续双重超跌",f.gate&lag)
    mark("rising","上涨占比高于昨日",f.inc>f.inc.shift(),f.inc.shift().notna())
    mark("improved","下偏 3 ATR 占比回落",f.a<f.a.shift(),f.a.shift().notna())
    mark("recovery","上涨占比由少于 20% 回复至至少 50%",(f.inc.shift()<.2)&(f.inc>=.5),f.inc.shift().notna())
    for n in (20,50,200):
        a=f["above"+str(n)]
        mark("ma"+str(n),f"过半股票在 MA{n} 上方",a>.50,a.notna())
        mark("ma"+str(n)+"dir",f"MA{n} 上方占比回升",a>a.shift(),a.shift().notna()&a.notna())
    low=f.inc.shift().rolling(250).quantile(24/249,interpolation="nearest")
    panic=f.wide.shift().rolling(250).quantile(225/249,interpolation="nearest")
    mark("cold","代理冰点，上涨占比偏低且大跌占比偏高",(f.inc<=low)&(f.wide>=panic),low.notna())
    mark("hl_negative","250 日净新高率 ≤ −10%",f.net<=-.1,f.net.notna())
    mark("hl_positive","250 日净新高率 ≥ 10%",f.net>=.1,f.net.notna())
    mark("hl_relief","250 日新低占比回落",f.lo<f.lo.shift(),f.lo.notna()&f.lo.shift().notna())
    mark("hl10","高低点比率 10 日均值 ≥ 50%",f.hl10>=.5,f.hl10.notna())
    mark("hl10_turn","高低点比率 10 日均值回升",f.hl10>f.hl10.shift(),f.hl10.notna()&f.hl10.shift().notna())
    mark("panic_combo","代理冰点且净新高率 ≤ −10%",(f.inc<=low)&(f.wide>=panic)&(f.net<=-.1),
         f.net.notna()&low.notna())
    mark("breadth3","近 3 日上涨占比均值 ≥ 50%",f.inc.rolling(3).mean()>=.5,f.inc.rolling(3).count()>=3)


def rank_states(lib,q,x):
    m=data()
    names={"r5":"5 日涨跌","r20":"20 日涨跌","r60":"60 日涨跌","vol":"量比","d":"EMA26 乖离",
           "z":"ATR 偏离","atr":"ATR 波动率","amt":"成交额代理"}
    vals=np.full((len(names),x.n),np.nan)
    order=np.argsort(x.t);dates,first,nums=np.unique(x.t[order],return_index=True,return_counts=True)
    for t,i,n in zip(dates,first,nums):
        idx=order[i:i+n];bars=m.bar[t];elig=(bars["valid"]>0)&(bars["px"]>=2)&(bars["amt"]>=3.e7)
        for j,k in enumerate(names):
            raw=bars[k]
            sample=np.sort(raw[elig&np.isfinite(raw)])
            if not len(sample):continue
            local=raw[x.s[idx]]
            rank=(np.searchsorted(sample,local,"left")+np.searchsorted(sample,local,"right"))/(2*len(sample))
            vals[j,idx]=np.where(np.isfinite(local),rank,np.nan)
    for j,(k,title) in enumerate(names.items()):
        v=vals[j]
        for cut,txt in [(1,"最高"),(-1,"最低")]:
            lib.add(f"rank{cut}_{k}","市场相对位置",title+"处于同期市场"+txt+"的 20%",
                     v>=.8 if cut==1 else v<=.2,np.isfinite(v),src="截面")
    np.save(OUT/"ranks.npy",vals.astype("<f4"))


if __name__=="__main__":
    q,x=inputs();lib=Library(x)
    f=series(q);save(f,"calendar")
    market(lib,f);print("breadth",len(lib.codes),flush=True)
    rank_states(lib,q,x);lib.export("context")
    print("context",len(lib.codes),flush=True)
