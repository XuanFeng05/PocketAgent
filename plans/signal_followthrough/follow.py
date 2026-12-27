"""Explicit post-discovery rules, including reversion of laggards and short tail protection."""
from frozen import np,pd,OUT,Tape,load_batch,save,read,MODES,profit
from simulate import Engine,summarize,first
from catalogue import BASE,BY_ID,Plan
from fixed_comparison import periods,load_arrays
import time


def extra_menu():
    out=[]
    for n in [23,25,30,35,45,50]:
        out.append(Plan(f"extend_under_{n}",1,"laggard",f"第 19 日未盈利，延至 {n} 日","under",19,n))
    for n in [23,25,26,27,28,32,35]:
        out.append(Plan(f"until_{n}",1,"duration",f"全体至第 {n} 日",cap=n))
    for n in [30,40,60]:
        for s,expr in [("soft5","净亏不超 5%"),("soft10","净亏不超 10%"),("soft15","净亏不超 15%"),
                   ("deep","净亏至少 10%"),("near0","盈亏在 ±5%"),("mild","净亏 5% 至 10%"),
                   ("under_broad","仍亏且市场过半站回均线"),("under_panic","仍亏且市场超跌占比至少 10%"),
                   ("under_cold","仍亏且市场超涨占比未达 5%"),("under_stable","仍亏且未再创新低"),
                   ("under_dry","仍亏且当日缩量"),("high_wait","刚创近 5 日收盘新高且盈利"),
                   ("under_firm","仍亏但近 5 日回升且亏损不到 10%")]:
            out.append(Plan(f"long_{s}_{n}",1,"laggard",f"{expr}，延至 {n} 日",s,19,n))
        for gain in [0,5,10]:
            key=f"recover{gain}_{n}"
            out.append(Plan(key,1,"recovery",f"未盈利延至 {n} 日，盈利达到 {gain}% 次开退出",
                            "under",19,n,"return_to",gain/100,20))
        for loss in [10,15]:
            out.append(Plan(f"limit{loss}_{n}",1,"recovery",f"亏损不超 {loss}% 延至 {n} 日，再破线则次开",
                         "soft"+str(loss),19,n,"fail_limit",loss/100,20))
    for stop in [20,30,40,50,60,70,80]:
        if stop>50:
            out.append(Plan("hard"+str(stop),-1,"safety",f"收盘上涨 {stop}% 次开回补",guard="close_stop",level=stop*.01))
        for take in [10,15,20,30]:
            out.append(Plan(f"net{take}_{stop}",-1,"safety",
                         f"收盘跌 {take}% 或涨 {stop}% 次开回补",guard="two_sided",level=stop*.01,when=0,
                         test="goal"+str(take)))
    for a in [10,20,30,40]:
        for name,label in [("twice","连续 2 日达到"),("excess","涨幅超市场 10 个点且达到"),
                           ("again","收盘再创新高且达到"),("fade","市场不强而个股达到")]:
            out.append(Plan(f"heat_{name}_{a}",-1,"acceleration",f"{label} +{a}% 后次开回补",
                         guard=name,level=a*.01))
    for market in ("noheat","notdual","steady","not_violent","not_limit","notrich"):
        for n in (30,50):
            out.append(Plan(f"screen_{market}_{n}",-1,"screen",
               BY_ID["admit_"+market].label+f"，收盘跌 20% 或涨 {n}% 回补",
               test=market,guard="screen_band",level=n*.01))
    for n in (10,20,30):
        for stop in (40,60):
            out.append(Plan(f"audit_{n}_{stop}",-1,"safety",
               f"收盘跌 20% 或涨 {stop}%，或 D{n} 未盈利则回补",
               "lose",n,60,"screen_band",stop*.01))
    return out


EXTRA=extra_menu()
CAT={**BY_ID,**{p.key:p for p in EXTRA}}
assert len(CAT)==len(BY_ID)+len(EXTRA)


class More(Engine):
    def go(self,p):
        return super().go(CAT[p] if isinstance(p,str) else p)

    def __init__(self,b):
        super().__init__(b)
        if b.side==1:
            r=profit(1,b["c"][:,19])
            lose=self.extend["under"]
            for n in [5,10,15]:self.extend[f"soft{n}"]=lose&(r>=-n*.01)
            self.extend.update(deep=lose&(r<-.1),near0=(np.abs(r)<.05)&b["q"][:,19],
                mild=lose&(r>=-.1)&(r<-.05),under_broad=lose&self.extend["broad"],
                under_panic=lose&(b.env("panic",19)>=.1),under_cold=lose&self.extend["cool"],
                under_stable=lose&(b["close"][:,19]>np.min(b["close"][:,14:19],axis=1)),
                under_dry=lose&self.extend["vol"],high_wait=self.extend["pay"]&self.extend["recent_high"],
                under_firm=self.extend["soft10"]&self.extend["strong"])

    def guard_day(self,plan):
        z=plan.guard
        if z not in ("return_to","fail_limit","two_sided","screen_band","twice","excess","again","fade"):
            return super().guard_day(plan)
        k=(z,plan.level,plan.start,plan.test)
        if k in self.cache:return self.cache[k]
        b=self.b;c=b["c"]
        if z=="return_to":hit=profit(1,c)>=plan.level
        elif z=="fail_limit":hit=profit(1,c)<-plan.level
        else:
            high=c>=1.+plan.level
            if z in ("two_sided","screen_band"):
                goal=int(plan.test[4:])*.01 if z=="two_sided" else .20
                hit=high|(c<=1.-goal)
            elif z=="twice":
                hit=high&np.roll(high,1,axis=1)
                hit[:,:2]=False
            elif z=="again":
                high_close=np.maximum.accumulate(b["close"][:,1:],axis=1)
                hit=high&(c>np.column_stack([np.ones((b.n,2)),high_close[:,:-1]]))
            elif z=="excess":
                market_close=b.mc.market.to_numpy()[b.x]
                seq=np.cumprod(1.+market_close[:,1:],axis=1)
                hit=high&(c>np.column_stack([np.ones(b.n),seq])+.1)
            elif z=="fade":
                hit=high&(b.mc.breadth.to_numpy()[b.x]<.50)
        hit &= b["q"]
        hit[:,:plan.start]=False
        value=first(hit)+1
        self.cache[k]=value
        return value


def all_outcomes(side):
    table=load_arrays(side)
    with np.load(OUT/(MODES[side]+"_post.npz")) as g:
        keys=g["labels"].tolist()
        arr={k:g[k] for k in g.files if k!="labels"}
        table.update({name:{k:a[j] for k,a in arr.items()} for j,name in enumerate(keys)})
    return table


def main():
    tape=Tape();rows=[]
    for side in (1,-1):
        b=load_batch(side)
        eng=More(b);base=eng.go(BASE[side])
        tests=[p for p in EXTRA if p.side==side]
        masks=periods(b,tape)
        out={name:np.empty((len(tests),b.n),dtype=a.dtype) for name,a in base.items()}
        for i,p in enumerate(tests):
            sample=eng.go(p)
            for col in sample:out[col][i]=sample[col]
            for period,use in masks.items():
                rows.append(dict(period=period,**p.export(),**summarize(b,sample,base,use)))
        np.savez(OUT/(MODES[side]+"_post.npz"),labels=np.array([p.key for p in tests]),**out)
        print(side,len(tests),flush=True)
    a=pd.DataFrame(rows)
    save(a,"post")
    merged=pd.concat([read("summary").assign(stage="first"),a.assign(stage="extra")],ignore_index=True)
    save(merged,"results")
    print(merged.query("period=='full' & key in ['L20','keep_under_40','long_soft10_40','recover0_40','S60','sprofit20','net20_50','net20_40','net15_40','heat_again_30']")[
        ["key","ret","delta","win","days","risk","loss20","hard","wiped","financed"]].round(5).to_string(index=False))


if __name__=="__main__":main()
