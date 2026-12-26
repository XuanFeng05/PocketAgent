"""Re-test market and single-stock timing using the frozen screen and identical starts."""
from engine import np,pd,dates,Study,confirm,shock,tradable,bit
from dense import picks
from market import anchors
from risk import horizon, drawdown
from session_limits import guard
from archive import OUT
from functools import lru_cache


def test_gate(market,t,rule,limit):
    if rule.startswith("lag"):
        return t+int(rule[3:])
    if rule in ["recover","narrow","up60","turn2","third","rally","strong","majority","rebound"]:
        return confirm(market,t,rule,limit)
    for j in range(t+1,t+limit+1):
        x=market.iloc[j]
        b,a,u=x.b,x.a,x.inc
        if rule=="heat":ok=b>=.30 and a>=.10
        elif rule=="persistent":ok=b>=.20 and a>=.10
        elif rule=="calm":ok=x.wide<=.01 and b<market.b.iat[j-1]
        elif rule=="recover_in":ok=u>=.6 and b>=.2 and a>=.10
        elif rule=="upper":ok=x.strength>=.60 and x.ret>0
        elif rule=="cool":ok=b<.2
        elif rule=="second":ok=b>market.b.iat[t] and a>market.a.iat[t]
        else:raise ValueError(rule)
        if ok:return j
    return None


def local(m,t,j,k):
    a=m.bar[j];p=m.bar[j-1]
    valid=(a["valid"]>0)&(a["d"]<0)&~shock(a)
    if k=="efi":return valid&(bit(a,33)|bit(a,37))
    if k=="rsi":return valid&bit(a,58)
    if k=="low_rsi":return valid&bit(a,60)
    if k=="boll":return valid&bit(a,76)
    if k=="advance":return valid&(a["move"]>0)
    if k=="newhigh":return valid&(a["c"]>p["h"])&(p["valid"]>0)
    if k=="atr":return valid&(a["z"]>=-2)&(p["z"]< -2)
    if k=="red":return valid&(a["c"]>a["o"])
    if k=="dry":return valid&(a["vol"]<1)
    if k=="recover":return valid&~bit(a,22)
    if k=="efi_neg":return valid&bit(a,33)
    raise ValueError(k)


def variants(s,t,d,selected):
    f=s.f;m=s.m
    seed=selected(t)
    def actions(j,z):
        if j is None:return {}
        return {j:z&(m.bar[j]["valid"]>0)}
    yield "immediate","frozen",actions(t,seed)
    for mode in (["lag"+str(i) for i in range(1,d+1)]+
                 ["recover","narrow","up60","turn2","third","rally","strong","majority","rebound",
                  "heat","persistent","calm","recover_in","upper","cool","second"]):
        j=test_gate(f,t,mode,d)
        yield mode,"frozen",actions(j,seed)
        yield mode,"fresh",actions(j,selected(j) if j is not None else seed)
        if j is not None:
            a=m.bar[j]
            ok=seed&(a["d"]<0)&~shock(a)
        else:ok=seed
        yield mode,"under",actions(j,ok)
    for local_rule in ("efi","rsi","low_rsi","boll","advance","newhigh","atr","red","dry","recover","efi_neg"):
        remain=seed.copy()
        group={}
        for j in range(t+1,t+1+d):
            mask=remain&local(m,t,j,local_rule)
            if mask.any():
                group[j]=mask
                remain[mask]=False
        yield local_rule,"local",group


def event(s,t,h,delay,group="discount_q"):
    """All decisions fixed at their own close. Empty dates keep 0 cash return."""
    m=s.m
    @lru_cache(None)
    def selected(j):
        return picks(m,j)[group]
    @lru_cache(None)
    def priced(j):
        curve,entered,available=horizon(m,j,h)
        x=s.mark(j,h)
        assert np.allclose(curve[-1,x.ok],x.ret[x.ok])
        return curve,entered,available,x.market
    seed=selected(t)
    for name,rule,orders in variants(s,t,delay,selected):
        size=total=filled=good=won=0
        ret=base=lag=0.
        returns=np.zeros(h+delay)
        for j,z in orders.items():
            if not z.any():continue
            curve,enter,available,benchmark=priced(j)
            n=int(z.sum())
            lag+=(j-t)*n
            size+=n
            filled+=int(enter[z].sum())
            good+=int(available[z].sum())
            ret+=curve[-1,z&available].sum()
            base+=benchmark*available[z].sum()
            won+=int((curve[-1,z&available]>0).sum())
            sums=curve[:,z].sum(1)
            returns[j-t:j-t+h]+=sums
            returns[j-t+h:]+=sums[-1]
        if size:returns/=size
        if rule=="local":assert size<=seed.sum()
        first_n=int(seed.sum())
        nav=1+returns
        yield dict(t=t,date=m.days[t],h=h,group=group,delay=delay,mode=name,rule=rule,
          n=first_n,proposed=size,filled=filled,marked=good,ok=int(good>0),lag=lag/size if size else np.nan,
          wins=won/good if good else np.nan,ret=ret/good if good else np.nan,
          edge=(ret-base)/good if good else np.nan,carry=returns[-1],
          quota=returns[-1]*size/max(1,first_n) if rule=="local" else returns[-1],
          common=returns[h-1],mae=min(0,returns.min()),dd=drawdown(nav))


def run():
    s=Study()
    out=[]
    for period in ["full","recent","old"]:
        for h,delay in [(20,5),(20,10),(5,5),(10,5),(60,5)]:
            ts=anchors(s.f,*dates(s.m,period),h,delay,"dual")
            for t in ts:
                guard()
                out.extend(dict(period=period,**r) for r in event(s,t,h,delay))
            print(period,h,delay,len(ts),flush=True)
    d=pd.DataFrame(out)
    ref=d[d["mode"]=="immediate"].set_index(["period","t","h","delay"])
    d=d.join(ref[["carry","mae","dd"]],on=["period","t","h","delay"],rsuffix="_baseline")
    d["extra"]=d.quota-d.carry_baseline
    d["common_extra"]=d.common-d.carry_baseline
    d["dd_delta"]=d.dd-d.dd_baseline
    d["improved"]=d.extra>1e-8
    d["positive"]=d.carry>0
    d["breach"]=d.dd>.15
    d.to_parquet(OUT/"delay_events.parquet",index=False)
    g=d.groupby(["period","h","delay","mode","rule"])
    q=g["n proposed filled marked ok lag wins ret edge carry quota common mae dd extra common_extra dd_delta improved positive breach".split()].mean()
    q["events"]=g.size()
    q["trades"]=g.ok.sum()
    q["worst"]=g.carry.min()
    q["max_dd"]=g.dd.max()
    q["min_path"]=g.mae.min()
    q["omit_best_extra"]=(g.extra.sum()-g.extra.max())/(g.size()-1)
    q.reset_index().to_csv(OUT/"delay.csv",index=False)


if __name__=="__main__":run()
