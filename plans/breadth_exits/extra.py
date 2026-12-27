"""Post-screen diagnostics. Conditions use only observed closes through the signal date."""
from tape import np,pd,OUT,ENTRY,H
from sell import simulate
from rules import Rule,LOOKUP
from evaluate import Ledger,summarize,PATHS
from dataclasses import replace

FAST="fast3_8"


def policies():
    specs=[]
    def define(k,family,label,kind,a=0,b=0,source=None):
        r=Rule(k,family,label) if source is None else replace(source,key=k,label=label,family=family)
        specs.append((r,kind,a,b))
    for h in (1,3,5,20):
        for gain in (5,8,10,12,15,20):
            define(f"fast{h}_{gain}","全组快速兑现",f"前 {h} 日全组涨 {gain}% 后次开","fast",h,gain)
            define(f"own{h}_{gain}","单股快速兑现",f"前 {h} 日个股涨 {gain}% 后次开","own",h,gain)
    for d in (3,5,8,10,12,15):
        define(f"group_loss{d}","共同风险","全组收盘亏 %d%% 后次开"%d,"loss",d)
        define(f"group_dd{d}","共同风险","全组收盘回撤 %d%% 后次开"%d,"dd",d)
        for g in (5,8,10,15):
            define(f"group_tr{g}_{d}","共同回撤",f"全组涨 {g}% 后回落 {d}%","group_tr",g,d)
    for d in (3,5,10,15):
        for key in ("sl5","sl8","sl10","sl15","tp10","tp15","tp20","box15_10","box20_10","tr10_8"):
            r=LOOKUP[key]
            define(f"delay{d}_{key}","延后启用",f"第 {d+1} 日起 {r.label}","delay",d,source=replace(r,wait=d))
    for d in (3,5,10):
        define(f"weak{d}","市场复燃",f"全市场均跌 {d}% 后次开","weak",d)
        define(f"cold{d}","市场复燃",f"上涨占比 ≤ {d}% 后次开","cold",d)
    for g in (3,5,8,10):
        define(f"panic{g}","情绪高潮",f"市场涨超 {g}% 且组盈利后次开","pop",g)
        define(f"wide{g}","情绪高潮",f"上涨 ≥ 85% 且组盈 ≥ {g}%","wide",g)
    for h in (3,5,10):
        for g in (0,5,10):
            define(f"thaw{h}_{g}","恢复失败",f"第 {h} 日全组仍亏 ≥ {g}% 后次开","timeout",h,g)
    for g in (5,10,15):
        for d in (5,10,15):
            define(f"vol{g}_{d}","单股回吐",f"个股收盘涨 {g}% 后跌破前 {d} 日低点","floor",g,d)
        for key in ("sl8","sl10","sl15","tp20","box20_10"):
            r=LOOKUP[key]
            define(f"hybrid{g}_{key}","快速兑现加保护",f"前三日组涨 {g}% 或 {r.label}","fast",3,g,r)
    return specs


class Extra:
    def __init__(self,s):
        self.s=s
        self.specs=policies()
        self.mapping={x[0].key:x for x in self.specs}
        assert len(self.mapping)==len(self.specs)
        self.book=np.where(s.active,s.t["valuation"]-1.,0)
        self.g=s.mean(self.book)
        self.peak=np.maximum(0,np.maximum.accumulate(self.g,axis=0))
        self.draw=1-(1+self.g)/(1+self.peak)
        self.daily=pd.read_csv(ENTRY/"calendar.csv")
        assert np.all(self.daily.date.to_numpy()[s.events.t]==s.events.date)
        ix=s.events.t.to_numpy()[None,:]+np.arange(1,H+1)[:,None]
        self.adv=self.daily.inc.to_numpy()[ix]
        self.move=self.daily.ret.to_numpy()[ix]
        self.age=np.arange(1,H+1)[:,None]
    def signals(self,key):
        r,kind,a,b=self.mapping[key]
        g=self.g
        sell=22
        if kind=="delay":return None
        if kind=="fast":mask=(self.age<=a)&(g>=b/100)
        elif kind=="own":return ((self.age<=a)&(self.book>=b/100)).astype("i2")*22
        elif kind=="loss":mask=g<=-a/100;sell=21
        elif kind=="dd":mask=self.draw>=a/100;sell=21
        elif kind=="group_tr":mask=(self.peak>=a/100)&(self.draw>=b/100)
        elif kind=="weak":mask=self.move<=-a/100;sell=21
        elif kind=="cold":mask=self.adv<=a/100;sell=21
        elif kind=="pop":mask=(self.move>=a/100)&(g>0)
        elif kind=="wide":mask=(self.adv>=.85)&(g>=a/100)
        elif kind=="timeout":mask=(self.age==a)&(g<=-b/100);sell=21
        elif kind=="floor":
            hit=np.zeros_like(self.book,dtype="i2")
            high=np.maximum.accumulate(self.book,axis=0)
            for i in range(b,H):
                lows=self.s.t["l"][i-b:i].min(0)
                hit[i]=((high[i]>=a/100)&(lows>0)&(self.s.t["c"][i]<lows)&self.s.t["quoted"][i])*22
            return hit
        else:raise ValueError(kind)
        return mask[:,self.s.e].astype("i2")*sell
    def make(self,key,order="low_first",**kwargs):
        if key not in self.mapping:return simulate(LOOKUP[key],self.s.t,mode=order,**kwargs)
        return simulate(self.mapping[key][0],self.s.t,mode=order,external=self.signals(key),**kwargs)


def main():
    s=Ledger()
    e=Extra(s)
    LOOKUP.update({r.key:r for r,_,_,_ in e.specs})
    tables=[]
    for mode in PATHS:
        tables.append(s.run(LOOKUP["hold20"],mode)[0])
        for r,kind,a,b in e.specs:
            tab=s.rows(e.make(r.key,mode))
            tables.append(tab.assign(rule=r.key,order=mode))
    d=pd.concat(tables,ignore_index=True)
    d.to_parquet(OUT/"extra_windows.parquet",index=False)
    summary=summarize(s.events,d)
    summary.to_csv(OUT/"extra_metrics.csv",index=False,encoding="utf-8-sig")
    print(len(e.specs),"additional hypotheses")
    print(summary[summary.dominate].groupby(["period","order"]).size())


if __name__=="__main__":main()
