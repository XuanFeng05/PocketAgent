"""Single decision per frozen opening. Precompute the first eligible fill after every session."""
from dataclasses import dataclass
from frozen import np,pd,N,FEE,BUY,SELL,BUY_C,SELL_C,SHORT_OK,profit
from catalogue import BASE,BY_ID
from decisions import ok_long,ok_short,close_guard,recheck

# 0: unchanged deadline, 1: reverse signal, 2: scheduled review,
# 3: guard from a close, 4: intraday buyback, 5: entry skipped
LABELS=["预定期限","首次强反向","定日复查","收盘保护","盘中保护","未开仓"]
KINDS=["估值","开盘","收盘","盘中触价","现金"]


def first(mask):
    return np.where(mask.any(axis=1),np.argmax(mask,axis=1),N+2)


class Engine:
    def __init__(self,b):
        self.b=b;self.side=b.side
        self.i=np.arange(b.n);self.n=b.n
        self.full=np.ones(b.n,bool)
        self.opp=first(b.opp)+1
        self.opp=np.minimum(self.opp,N+2)
        self.restrictions()
        self.cumrisk()
        self.extend=ok_long(b) if b.side==1 else {}
        self.admit=ok_short(b) if b.side==-1 else {}
        self.cache={}

    def restrictions(self):
        b=self.b
        flags=b["flags"]
        self.op_ok=(flags&(SELL if b.side==1 else BUY))>0
        self.cl_ok=(flags&(SELL_C if b.side==1 else BUY_C))>0
        future=np.where(self.op_ok,np.arange(N+1),N+1)
        q=np.minimum.accumulate(future[:,::-1],axis=1)[:,::-1]
        self.next=np.column_stack([q,np.full((b.n,3),N+1)])

    def cumrisk(self):
        b=self.b
        net=profit(b.side,b["close"])
        net[:,0]=0.
        # Keep separate capital-relative price lows, prior peaks and drawdowns.
        self.low=np.minimum.accumulate(net,axis=1)
        self.high=np.maximum.accumulate(1.+net,axis=1)
        self.dd=np.maximum.accumulate(1.-(1.+net)/self.high,axis=1)
        # Intraday high or low is included only if still held for the whole day.
        x=np.where(b["q"],b["h"] if b.side==-1 else b["l"],1.)
        extreme=profit(b.side,x)
        extreme[:,0]=0.
        self.intra=np.minimum.accumulate(extreme,axis=1)

    def guard_day(self,plan):
        k=(plan.guard,plan.level,plan.start)
        if k not in self.cache:self.cache[k]=first(close_guard(self.b,plan))+1
        return self.cache[k]

    def go(self,p):
        if isinstance(p,str):p=BY_ID[p]
        assert p.side==self.side
        b=self.b;i=self.i
        live=self.admit[p.test] if p.group=="screen" else self.full
        when=self.opp.copy()
        why=np.where(when<=N,1,0)
        cap=np.full(self.n,p.cap,int)
        if p.side==1 and p.test:cap[~self.extend[p.test]]=20
        if p.when and p.side==-1:
            condition=recheck(b,p.when,p.test)
            hit=condition&(p.when+1<when)
            why[hit]=2;when[hit]=p.when+1
        if p.guard and p.guard!="intraday":
            fired=self.guard_day(p)
            change=(fired<when)&(fired<=cap)
            why[change]=3;when[change]=fired[change]
        price=np.zeros(self.n)
        use_now=np.zeros(self.n,bool)
        if p.guard=="intraday":
            # A buy-stop is rounded up to the next raw cent. No fictional fill into
            # a locked upper limit. Observe entry-day prices, never buy back on D1.
            tick=np.divide(b["c"],b["px"],out=np.ones_like(b["c"]),where=b["q"])*.01
            barrier=np.ceil((1.+p.level)/tick-1.e-7)*tick
            trigger=b["q"]&(b["h"]>=barrier-1.e-9)
            trigger[:,:p.start]=False
            d=first(trigger)
            meet=(d<when)&(d<=cap)
            d=np.minimum(N,d)
            gap=b["o"][i,d]>=barrier[i,d]-1.e-9
            price=np.where(gap,b["o"][i,d],barrier[i,d])
            use_now=meet&np.where(gap,self.op_ok[i,d],price<b["ceiling"][i,d]-1.e-9)
            intra=use_now&~gap
            when[meet]=d[meet]
            why[meet]=4
        else:intra=use_now
        deadline=when>cap
        when=np.minimum(when,cap)
        why[deadline]=0
        close=deadline&self.cl_ok[i,cap]
        delayed=(deadline&~close)|((why==4)&~use_now)
        opening=self.next[i,when+delayed]
        exit_day=np.where(close|use_now,when,opening)
        marked=exit_day>N
        exit_day=np.minimum(exit_day,N)
        price=np.where(use_now,price,b["o"][i,exit_day])
        price[close]=b["c"][i[close],exit_day[close]]
        price[marked]=b["close"][marked,N]
        sale=np.where(marked,0,np.where(close,2,np.where(intra,3,1)))
        assert np.isfinite(price).all() and np.all(price>0) and np.all(exit_day>=2)
        last_full=exit_day-((sale==1)|(sale==3)).astype(int)
        days=exit_day-(sale==1).astype(int)
        net=profit(self.side,price)
        mae=np.minimum(net,self.low[i,last_full])
        draw=np.maximum(self.dd[i,last_full],1.-(1.+net)/self.high[i,last_full])
        adverse=np.minimum(net,self.intra[i,last_full])
        blocked=(marked|(exit_day>when))
        why=np.where(live,why,5)
        def counted(x):return np.where(live,x,0.)
        return dict(net=counted(net),days=counted(days).astype("u1"),mae=counted(mae),
            dd=counted(draw),adverse=counted(adverse),ratio=np.where(live,price,1.),
            entered=live,marked=live&marked,blocked=live&blocked,
            reason=why.astype("u1"),sale=np.where(live,sale,4).astype("u1"),
            due=np.where(live,when,0).astype("u1"),day=np.where(live,exit_day,0).astype("u1"))


def summarize(b,x,base,mask=None):
    if mask is None:mask=np.ones(b.n,bool)
    keep=x["entered"][mask]
    y=x["net"][mask];r=base["net"][mask]
    n=len(y);used=keep.sum()
    if n==0:raise ValueError("Empty sample")
    t=b["t"][mask]
    num=np.bincount(t)
    w=1./num[t]/np.sum(num>0)
    delta=y-r
    def conditional(z):return z[keep].mean() if used else np.nan
    def risk(z):return np.mean(z<=-.2)
    z=x["mae"][mask]
    high=x["adverse"][mask]
    dd=x["dd"][mask]
    age=x["days"][mask].astype(float)
    extra=age-base["days"][mask]
    changed=((x["day"]!=base["day"])|(x["sale"]!=base["sale"])|(x["entered"]!=base["entered"]))[mask]
    rawr=profit(b.side,x["ratio"][mask],.003)
    seq=np.argsort(y)
    worst_n=max(1,int(np.ceil(n*.05)))
    return dict(n=n,dates=int(np.sum(num>0)),used=int(used),retained=keep.mean(),
        ret=y.mean(),traded=conditional(y),ref=r.mean(),win=conditional(y>1.e-12),ref_win=(r>1.e-12).mean(),
        cash_win=(y>1.e-12).mean(),med=np.median(y),median_traded=np.median(y[keep]) if used else np.nan,
        days=age.mean(),active_days=conditional(age),avg_extra=extra.mean(),
        ret_day=w@y,ref_day=w@r,delta=delta.mean(),delta_day=w@delta,tail_mean=y[seq[:worst_n]].mean(),
        risk=risk(z),risk_active=conditional(z<=-.2),ref_risk=risk(base["mae"][mask]),
        intra_risk=risk(high),ref_intra=risk(base["adverse"][mask]),
        loss20=risk(y),ref_loss20=risk(r),hard=int((z<=-1).sum()),ref_hard=int((base["mae"][mask]<=-1).sum()),
        hard_intra=int((high<=-1).sum()),ref_hard_intra=int((base["adverse"][mask]<=-1).sum()),
        wiped=int((y<=-1).sum()),ref_wiped=int((r<=-1).sum()),
        dd=dd.mean(),ref_dd=base["dd"][mask].mean(),draw90=np.quantile(dd,.9),
        worst=y.min(),best=y.max(),fee30=np.where(keep,rawr,0.).mean(),
        financed=(y-.06*age/250.).mean() if b.side==-1 else np.nan,
        change_n=int(changed.sum()),change=changed.mean(),extended=int((extra>0).sum()),
        helped=int((delta>1.e-10).sum()),hurt=int((delta< -1.e-10).sum()),
        gain=np.maximum(delta,0.).mean(),cost=np.maximum(-delta,0.).mean(),
        saved=int(((r< -1.e-12)&(delta>1.e-10)).sum()),
        cut_win=int(((r>1.e-12)&(delta< -1.e-10)).sum()),
        winner_lost=int(((r>1.e-12)&(y<=1.e-12)).sum()),
        loser_saved=int(((r< -1.e-12)&(y>=-1.e-12)).sum()),
        marked=int(x["marked"][mask].sum()),blocked=int(x["blocked"][mask].sum()),
        over20=int((age>20).sum()),by_opp=int((x["reason"][mask]==1).sum()))
