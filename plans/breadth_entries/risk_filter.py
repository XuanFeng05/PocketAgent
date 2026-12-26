"""Additional entry-side risk alerts, without exits or capital allocation."""
from archive import np,pd,OUT,HORIZONS,Market
from engine import Study,dates,shock,tradable
from dense import picks
from risk import horizon,drawdown
from market import signals,anchors
from resilience import spacing
from session_limits import guard
from functools import lru_cache


def warnings(f):
    # All quantities at the current close or before.
    s=f.strength
    index=(1+f.ret).cumprod()
    historic=index.shift(5)
    result={"base":np.ones(len(s),bool)}
    for q in (10,15,20,25,30,40,50):
        result["close"+str(q)]=s>=q/100
        result["adv"+str(q)]=f.inc>=q/100
    for q in (2,3,4,5):
        result["fall"+str(q)]=f.ret> -q/100
    result.update(
        middle=s>=.5,panic=f.panic<.25,thaw=f.wide<.10,
        locked=f.n/f.quoted>=.9,
        trend=index>index.rolling(120).mean(),
        deep=(index/index.rolling(60).max())<=.9,
        cool=(historic/historic.shift(115)-1)<.40,
        calm=index/index.shift(5)>.90,
        not_new_low=index>index.shift().rolling(5).min(),
        improving=f.b<f.b.shift(),
        below_half=f.b<.5,
        normalized=f.a<.25,
        volume=f.big<.1,
        persistence=(f.b.shift()>=.20)&(f.a.shift()>=.1),
        was_weak=s.shift()<.25,
        remaining=(s>=.25)&(f.b<.60),
        assisted=(s>=.25)|(f.inc>=.20))
    return {k:np.asarray(v,bool) for k,v in result.items()}


def conditional(s,t,j,hold,mode,selected):
    z=selected(t)
    if j!=t:
        if mode=="fresh":z=selected(j)
        elif mode=="frozen":
            z=z&(s.m.bar[j]["valid"]>0)
        elif mode=="keep":
            q=s.m.bar[j]
            z=z&(q["valid"]>0)&~shock(q)&(q["d"]<0)
        else:raise ValueError(mode)
    return z


def calculate(s):
    m=s.m
    f=s.f
    checks=warnings(f)
    dual=signals(f,"dual")
    @lru_cache(400)
    def selected(t):
        return picks(m,t)["discount_q"]
    @lru_cache(100)
    def path(t,h):
        return horizon(m,t,h)
    @lru_cache(10000)
    def metrics(t,j,h,mode):
        if j is None:
            return dict(traded=0,n=0,filled=0,carry=0.,dd=0.,mae=0.,tail=0.,common=0.,lag=None)
        curve,buy,ok=path(j,h)
        z=conditional(s,t,j,h,mode,selected)
        valid=m.bar[j]["valid"]>0
        marked=z&ok
        if not z.any():return metrics(t,None,h,mode)
        results=curve[-1,marked]
        vals=curve[:,z]
        total=vals.mean(1);v=total[-1];dd=drawdown(1+total)
        market=curve[-1,valid].mean()
        return dict(traded=1,n=z.sum(),filled=(z&buy).sum(),observed=marked.sum(),
           ret=results.mean() if len(results) else np.nan,win=(results>0).mean() if len(results) else np.nan,
           carry=v,dd=dd,mae=min(0,total.min()),market=market,edge=v-market,tail=int(dd>.15),
           trade_dd=dd,loss10=(vals[-1]<-.10).mean(),profit=int(v>0),lag=j-t,
           common=total[max(0,h-(j-t)-1)],carry_trade=v)
    for period in ["full","old","recent","early","middle","late"]:
        left,right=dates(m,period)
        for h in HORIZONS:
            if h!=20 and period in ("early","middle","late"):continue
            ts=anchors(f,left,right,h,0,"dual")
            for rule,passed in checks.items():
                if h!=20 and rule not in ("base","close25","close20","close30","adv20"):continue
                for schedule in ["skip","recheck"]:
                    if schedule=="recheck" and rule not in ("base","close15","close25","close20","close30","close40","adv20","adv25","fall3","panic"):continue
                    tick=ts if schedule=="skip" else spacing(np.flatnonzero(dual&passed),left,right,h)
                    for t in tick:
                        j=t if passed[t] else None
                        yield dict(period=period,h=h,schedule=schedule,rule=rule,mode="frozen",t=t,
                             date=m.days[t],s=f.strength.iat[t],j=j,**metrics(t,j,h,"frozen"))
            if h not in (10,20,60):continue
            for t in anchors(f,left,right,h,5,"dual"):
                guard()
                for rule in ["base","close15","close20","close25","close30","close40","close50","adv20","adv25","fall3","panic"]:
                    passed=checks[rule]
                    for schedule in ["wait","joint_wait","skip_matched"]:
                        j=None
                        if passed[t]:j=t
                        elif schedule!="skip_matched":
                            j=next((k for k in range(t+1,t+6) if passed[k] and
                                  (schedule=="wait" or dual[k])),None)
                        for mode in (["frozen","fresh","keep"] if schedule!="skip_matched" else ["frozen"]):
                            yield dict(period=period,h=h,schedule=schedule,rule=rule,mode=mode,t=t,
                                 date=m.days[t],s=f.strength.iat[t],j=j,**metrics(t,j,h,mode))
        print(period,flush=True)


def main():
    s=Study()
    d=pd.DataFrame(calculate(s))
    d["realized"]=d.carry>0
    d["missed"]=d.traded==0
    base=d[(d.rule=="base")&(d.schedule!="recheck")].set_index(["period","h","schedule","mode","t"])
    d=d.join(base[["carry","dd","tail"]],on=["period","h","schedule","mode","t"],rsuffix="_base")
    d["diff"]=d.carry-d.carry_base
    d["drawdiff"]=d.dd-d.dd_base
    d["avoided"]=((d.tail_base==1)&(d["tail"]==0)).astype(int)
    d["omitted_gain"]=((d.carry_base>0)&d.missed).astype(int)
    d["omitted_loss"]=((d.carry_base<0)&d.missed).astype(int)
    d.to_parquet(OUT/"risk_filter_events.parquet",index=False)
    g=d.groupby(["period","h","rule","schedule","mode"])
    r=g["carry market edge dd trade_dd tail ret win loss10 profit lag diff drawdiff common carry_trade".split()].mean()
    r["events"]=g.size()
    r["active"]=g.traded.sum()
    r["exceed"]=g["tail"].sum()
    r["avoided"]=g.avoided.sum()
    r["missed_positive"]=g.omitted_gain.sum()
    r["missed_negative"]=g.omitted_loss.sum()
    r["worst"]=g.carry.min()
    r["best"]=g.carry.max()
    r["worst_path"]=g.mae.min()
    r["maxdd"]=g.dd.max()
    r["min_diff"]=g["diff"].min()
    r["exbestdiff"]=(g["diff"].sum()-g["diff"].max())/(g.size()-1)
    r.reset_index().to_csv(OUT/"risk_filters.csv",index=False)


if __name__=="__main__":main()
