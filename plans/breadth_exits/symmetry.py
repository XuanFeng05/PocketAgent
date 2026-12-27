"""Opposite-state exits and conditional stops. State queried after each actual close."""
from tape import np,pd,Market,H,OUT,bit
from evaluate import Ledger,summarize
from rules import Rule,LOOKUP
from sell import simulate


def definitions():
    defs={}
    def add(key,group,label,kind,a=0,b=0):
        defs[key]=(Rule(key,group,label),kind,a,b)
    for k in (5,10,15):
        add(f"rich{k}","反向过热",f"高于 EMA26 达 {k}% 后次开","hot",k)
        add(f"fade{k}","过热转弱",f"曾高于 EMA26 达 {k}%，转跌后次开","fade",k)
        add(f"richvol{k}","反向过热",f"高于 EMA26 达 {k}% 且异常放量","hotvol",k)
    for k in (1,2,3):
        add(f"posatr{k}","反向过热",f"高于 EMA26 达 {k} ATR 后次开","atr",k)
        add(f"posatrvol{k}","反向过热",f"高于 EMA26 达 {k} ATR 且异常放量","atrvol",k)
    for k in (0,10):
        for bit_id,label in [(39,"EFI2 创 60 日新高"),(49,"EFI13 创 60 日新高"),
                       (74,"收盘突破布林上轨"),(84,"放量三倍且上涨"),(86,"成交量创 60 日新高"),
                       (93,"收在日内顶部 10%")]:
            add(f"bit{bit_id}_{k}","盈利过热",f"收盘盈利达 {k}% 且"+label,"state",bit_id,k)
    for k in (5,10,15):
        for rel in (5,10,15):
            add(f"lagger{k}_{rel}","相对止损",f"亏 {k}% 且落后全组 {rel} 个百分点","lag",k,rel)
        for l in (5,10):
            add(f"after{k}_{l}","相对止损",f"亏 {k}% 且市场深跌占比降至 {l}% 以下","rev",k,l)
        for d in (2,3,5):
            add(f"persist{k}_{d}","持续亏损",f"连续 {d} 个收盘亏损 ≥ {k}%","pain",k,d)
    for k in (5,10,15):
        for d in (3,5,8):
            add(f"closefade{k}_{d}","回吐转弱",f"曾涨 {k}% 后回吐 {d}% 且同组回吐 3%","both",k,d)
    for k in (5,10,15):
        add(f"over{k}","集体过热",f"同批有 {k}% 股票高于 EMA26 达 10%","wide",k)
    return defs


class Symmetry:
    def __init__(self,s):
        m=Market()
        self.s=s
        self.defs=definitions()
        self.bars=m.bar[s.events.t.to_numpy()[s.e][None,:]+np.arange(1,H+1)[:,None],s.t["s"][None,:]]
        self.path=np.where(s.active,s.t["valuation"]-1.,0.)
        self.peak=np.maximum(0,np.maximum.accumulate(self.path,axis=0))
        self.dd=1.-(1.+self.path)/(1.+self.peak)
        group=s.mean(self.path)
        self.g=group[:,s.e]
        self.gdd=1-(1+self.g)/np.maximum(1,np.maximum.accumulate(1+self.g,axis=0))
        self.shift=self.bars["d"]
        self.atr=self.bars["z"]
        self.q=s.t["quoted"]&~s.t["blocked"]
    def trigger(self,key):
        s=self.s
        rule,kind,k,v=self.defs[key]
        q=self.q
        d=self.shift
        weak=self.path<=-k*.01
        sell=22
        if kind=="hot":yes=(d>=k*.01)&(self.path>0)
        elif kind=="fade":
            first=np.maximum.accumulate(q&(d>=k*.01),axis=0)
            yes=first&(self.bars["move"]<0)
        elif kind=="hotvol":yes=(d>=k*.01)&s.t["hot"]&(self.path>0)
        elif kind=="atr":yes=(self.atr>=k)&(self.path>0)
        elif kind=="atrvol":yes=(self.atr>=k)&s.t["hot"]&(self.path>0)
        elif kind=="state":yes=(self.path>=v*.01)&bit(self.bars,k)
        elif kind=="lag":yes=weak&(self.path<=self.g-v*.01);sell=21
        elif kind=="rev":yes=weak&(s.t["B"][1:]<v*.01);sell=21
        elif kind=="pain":
            history=np.cumsum(q&weak,axis=0)
            history[v:]-=history[:-v].copy()
            yes=history==v;sell=21
        elif kind=="both":yes=(self.peak>=k*.01)&(self.dd>=v*.01)&(self.gdd>=.03)
        elif kind=="wide":
            yes=s.mean((d>=.1)&q)[:,s.e]>=k*.01
            return yes.astype("i2")*22
        else:raise KeyError(kind)
        return (yes&q).astype("i2")*sell
    def make(self,key,**kw):
        return simulate(self.defs[key][0],self.s.t,external=self.trigger(key),**kw)


def main():
    s=Ledger();model=Symmetry(s)
    tables=[s.run(LOOKUP["hold20"])[0]]
    for key,(r,kind,k,v) in model.defs.items():
        LOOKUP[key]=r
        res=model.make(key)
        tables.append(s.rows(res).assign(rule=key,order="low_first"))
    df=pd.concat(tables,ignore_index=True)
    df.to_parquet(OUT/"symmetry_windows.parquet",index=False)
    q=summarize(s.events,df)
    q.to_csv(OUT/"symmetry_metrics.csv",index=False,encoding="utf-8-sig")
    print("rules",len(model.defs))
    print(q[q.dominate].groupby("period").size())
    print(q.query("period=='full'").nlargest(8,"ret")[["rule","ret","dd","maxdd","delta_ret","omitbest"]].round(5))


if __name__=="__main__":main()
