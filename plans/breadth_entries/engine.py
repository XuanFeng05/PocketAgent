"""Pure decision rules and a separate ex-post mark calculator.

A signal at close t observes only t and earlier. Blocked opening orders expire.
Event = one market date with an equally weighted cross-section, no capital sizing.
"""
from functools import lru_cache
from dataclasses import dataclass
from archive import np,pd,OUT,Market,bit,HORIZONS,COST
from market import market,anchors,confirm


def dates(m,period):
    bounds={
        "full":("2011-01-04","2026-11-28"),
        "early":("2011-01-04","2019-01-01"),
        "middle":("2019-01-01","2022-01-01"),
        "late":("2022-01-01","2026-11-28"),
        "recent":("2022-11-28","2026-11-28"),
        "old":("1997-01-01","2011-01-01"),
        "old1":("1997-01-01","2004-01-01"),
        "old2":("2004-01-01","2011-01-01"),
    }
    return tuple(m.index(x) for x in bounds[period])


def cutoff_group(names,day):
    return np.where(np.char.startswith(names,"688")|np.char.startswith(names,"689")|
                    (np.char.startswith(names,"3")&(day>="2020-08-24")),.2,.1)


def executable(m,t,strict=False):
    a=m.bar[t]
    op=a["op"]
    width=.05 if strict else np.where(m.star|(m.gem&(m.days[t]>="2020-08-24")),.20,.10)
    cap=np.floor(op/(1+a["gap"])*(1+width)*100+.5000001)/100
    return (op>0)&(op<cap-1e-7)


def liquidity_bins(m,a):
    valid=a["valid"]>0
    def ranks(x,k):
        fr=pd.Series(np.where(valid,x,np.nan)).rank(pct=True).fillna(1).to_numpy()
        return np.maximum(np.ceil(k*fr).astype(int)-1,0)
    return m.board*15+ranks(a["amt"],5)*3+ranks(a["atr"],3)


def shock(a):
    return bit(a,86)|(a["vol"]>=3)


def tradable(a):
    return (a["px"]>=2)&(a["amt"]>=3e7)


def screen(a,selection="dip"):
    eligible=a["valid"]>0
    dip=bit(a,22)
    if selection=="all":return eligible
    if selection=="dip":return dip
    if selection=="atrdip":return bit(a,30)
    if selection=="rsi":return a["valid"].astype(bool)&(a["rsi"]<30)
    if selection=="pass":return dip&~shock(a)
    if selection=="active":return dip&tradable(a)
    if selection=="ordinary":return dip&~shock(a)&tradable(a)
    if selection=="deep":return dip&bit(a,30)&~shock(a)
    if selection=="oversold":return dip&(a["rsi"]<30)&~shock(a)
    if selection=="shallow":return dip&(a["d"]>=-.15)&~shock(a)
    if selection=="extreme":return dip&(a["d"]<-.15)&~shock(a)
    if selection=="sudden":return dip&(a["r5"]<-.10)&~shock(a)
    if selection=="slow":return dip&(a["r5"]>=-.10)&~shock(a)
    if selection=="streak":return dip&bit(a,96)&~shock(a)
    if selection=="weakEfi":return dip&bit(a,36)&~shock(a)
    if selection=="noEfi":return dip&~(bit(a,39)|bit(a,40)|bit(a,49)|bit(a,50))&~shock(a)
    if selection=="shock":return dip&shock(a)
    if selection=="dry":return dip&(a["vol"]<1)&~shock(a)
    if selection=="noHigh":return dip&~bit(a,86)
    if selection=="no3x":return dip&(a["vol"]<3)
    if selection=="under15":return dip&(a["vol"]<1.5)&~shock(a)
    if selection=="lowATR":return dip&(a["atr"]<=.04)&~shock(a)
    if selection=="highATR":return dip&(a["atr"]>.04)&~shock(a)
    if selection=="weak60":return dip&(a["r60"]<-.1)&~shock(a)
    if selection=="newLow":return dip&bit(a,73)&~shock(a)
    if selection=="down":return dip&bit(a,1)&~shock(a)
    if selection=="old":return bit(a,99)
    raise ValueError(selection)


def confirm_names(m,t,j,selection="pass",rule="under"):
    a=m.bar[j]
    z=screen(m.bar[t],selection)&(a["valid"]>0)
    if rule=="frozen":return z
    if rule=="fresh":return screen(a,selection)
    if rule=="keep":return z&~shock(a)
    if rule=="remain":return z&~shock(a)&bit(a,22)
    if rule=="loose":return z&(a["d"]<0)
    ok=z&~shock(a)&(a["d"]<0)
    if rule=="under":return ok
    if rule=="turn":return ok&~bit(a,22)
    if rule=="efi":return ok&(bit(a,33)|bit(a,37))
    if rule=="positive":return ok&(a["move"]>0)
    if rule=="red":return ok&(a["c"]>a["o"])
    if rule=="boll":return ok&bit(a,76)
    if rule=="rsi":return ok&(a["rsi"]>=30)
    if rule=="mid":return ok&(a["c"]>=(a["h"]+a["l"])/2)
    if rule=="avoidGap":return ok&(a["move"]<.07)
    if rule=="vol":return ok&(a["vol"]<1.5)
    if rule=="liquid":return ok&tradable(a)
    if rule=="steady":return ok&(a["atr"]<=.04)
    if rule=="low":return ok&(a["c"]>=m.bar[t]["c"])
    raise ValueError(rule)


def mean(x):
    return float(np.mean(x)) if len(x) else np.nan


@dataclass
class Mark:
    ok:np.ndarray
    buy:np.ndarray
    ret:np.ndarray
    carry:np.ndarray
    clean:np.ndarray
    peer:np.ndarray
    strict:np.ndarray
    market:float
    win:float


class Study:
    def __init__(self):
        self.m=Market()
        self.f=market(self.m)
    @lru_cache(280)
    def mark(self,j,h):
        m=self.m
        assert h>0 and j+h<m.end
        end=m.bar[j+h]
        valid=m.bar[j]["valid"]>0
        buy=valid&executable(m,j+1)
        op=m.bar[j+1]["o"]
        path=m.bar[j+1:j+h+1]
        halted=(path["blocked"]>0).any(0)
        ok=buy&(end["c"]>0)&~halted
        clean=ok&(path["c"]>0).all(0)
        ret=np.zeros(len(valid))
        ret[ok]=end["c"][ok]/op[ok]*COST-1
        assert np.isfinite(ret[ok]).all() and (ret[ok]>-1).all()
        # Sensitivity only. Missing endpoint is marked at the last observed close;
        # quarantine still gets full loss. No using quotes after the horizon.
        carry=ret.copy()
        missing=np.flatnonzero(buy&~ok&~halted)
        if len(missing):
            prices=path["c"][:,missing]
            k=h-1-np.argmax(prices[::-1]>0,axis=0)
            carry[missing]=prices[k,np.arange(len(missing))]/op[missing]*COST-1
        carry[buy&halted]=-1
        ix=liquidity_bins(m,m.bar[j])
        freq=np.bincount(ix,weights=ok,minlength=45)
        peers=(np.bincount(ix,weights=ret,minlength=45)/np.maximum(freq,1))[ix]
        strict=ok&executable(m,j+1,True)
        return Mark(ok,buy,ret,carry,clean,peers,strict,mean(ret[ok]),mean(ret[ok]>0))

    def evaluate(self,z,j,h):
        """Arrays are fixed before observing which orders can be filled."""
        r=self.mark(j,h)
        assert not (z&(self.m.bar[j]["valid"]==0)).any()
        ids=z&r.ok
        n=int(z.sum())
        filled=int((z&r.buy).sum())
        x=r.ret[ids]
        good=len(x)
        if n:
            carry=mean(r.carry[z])
            worst=(x.sum()-(filled-good))/n
        else:carry=worst=0.
        v=mean(x)
        ok=bool(good)
        w=mean(x>0)
        return dict(proposed=n,filled=filled,marked=good,traded=int(ok),
            ret=v,wins=w,market=r.market if ok else np.nan,mwin=r.win if ok else np.nan,
            edge=v-r.market,wedge=w-r.win,peer=v-mean(r.peer[ids]),
            tail=mean(x<-.10),cash=0. if n==0 else float(x.sum()/n),
            carry=carry,writeoff=worst,local_strict=mean(r.ret[z&r.strict]),
            strict_edge=mean(r.ret[z&r.strict])-mean(r.ret[r.strict]),
            clean=mean(r.ret[z&r.clean]),clean_edge=mean(r.ret[z&r.clean])-mean(r.ret[r.clean]),
            clipped=mean(x.clip(-.2,.2)),clip_edge=mean(x.clip(-.2,.2))-mean(r.ret[r.ok].clip(-.2,.2)))

    def scheduled(self,t,h,mode="recover",selection="pass",rule="under",wait=5,common=False):
        j=confirm(self.f,t,mode,wait)
        row=dict(t=t,date=self.m.days[t],h=h,mode=mode,selection=selection,test=rule,
                b=self.f.b.iat[t],confirm=j,signal=None if j is None else self.m.days[j],
                lag=None if j is None else j-t,common=common)
        if j is None:
            row.update(traded=0,proposed=0,filled=0,marked=0,cash=0.,carry=0.,writeoff=0.)
            return row
        z=confirm_names(self.m,t,j,selection,rule)
        nh=h-(j-t) if common else h
        assert nh>0
        row.update(self.evaluate(z,j,nh))
        row.update(entry=self.m.days[j+1],mark=self.m.days[j+nh])
        return row
