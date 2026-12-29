"""Unlevered, side-by-side one-stock accounts. All decisions consume the previous close."""
from alert_review import *
from pair_data import STRICT_BC,STRICT_SC
from dataclasses import dataclass


@dataclass(frozen=True)
class Rule:
    label:str
    action:str
    forecast:str="C"
    gate:str="all"
    cap:int=20
    recovery:float=-1.
    lockdays:int=1


RULES=[Rule("hold","hold"),Rule("b80","buy","market","b80"),Rule("panic","buy","market","panic")]
for model in ("C","Self","Delta","EMA"):
    RULES.extend([Rule(model+"_buy","buy",model),Rule(model+"_early","early",model),
        Rule(model+"_avoid","avoid",model),Rule(model+"_protect","avoid",model,"calm"),
        Rule(model+"_b80","buy",model,"b80"),Rule(model+"_panic","buy",model,"panic")])


def position_signal(rank,rules,below,gate):
    shape=(len(rules),len(rank["C"]))
    buy=np.zeros(shape,bool);risk=buy.copy()
    for j,r in enumerate(rules):
        f=rank.get(r.forecast)
        if r.action=="hold":continue
        if r.action in ("buy","early"):
            buy[j]=(f>=.90 if f is not None else True)
            if r.gate=="b80":buy[j]&=below>=.8
            if r.gate=="panic":buy[j]&=gate
        if r.action in ("early","avoid"):
            risk[j]=f<=.10
            if r.gate=="calm":risk[j]&=below<.8
    return buy,risk


class Accounts:
    """An account can either hold shares of its own name or be entirely in cash."""
    def __init__(self,n,rules,fee=.001,strict=False):
        self.rules=rules;self.fee=fee;self.strict=strict
        shape=(len(rules),n);self.shape=shape
        self.avoid=np.array([r.action=="avoid" for r in rules])[:,None]
        self.start=np.array([r.action in ("hold","avoid") for r in rules])[:,None]
        self.early=np.array([r.action=="early" for r in rules])[:,None]
        self.cap=np.array([r.cap for r in rules])[:,None]
        self.recovery=np.array([r.recovery for r in rules],dtype="f4")[:,None]
        self.lockdays=np.array([r.lockdays for r in rules])[:,None]
        self.dynamic=self.recovery>=0.
        self.check_recovery=bool(self.dynamic.any())
        self.buy_after=np.zeros(shape,"i4");self.sell_after=self.buy_after.copy()
        self.cash=np.ones(shape);self.shares=np.zeros(shape)
        self.peak=np.ones(shape);self.dd=np.zeros(shape)
        self.due=np.full(shape,100000,"i4");self.skip_to=np.full(shape,-1,"i4")
        self.sell_pending=np.zeros(shape,bool)
        self.exposure=np.zeros(shape,"i4");self.buys=self.exposure.copy();self.sells=self.exposure.copy()
        self.miss=self.exposure.copy();self.rejected=self.exposure.copy();self.calls=self.exposure.copy()
        self.early_exits=self.exposure.copy()
        self.ids=0

    def buy(self,ok,price):
        i,s=np.where(ok)
        if len(i):
            assert (self.shares[i,s]==0).all()
            self.shares[i,s]=self.cash[i,s]/(price[s]*(1+self.fee))
            self.cash[i,s]=0
            self.buys[i,s]+=1

    def sell(self,ok,price):
        i,s=np.where(ok)
        if len(i):
            assert (self.shares[i,s]>0).all()
            self.cash[i,s]=self.shares[i,s]*price[s]*(1-self.fee)
            self.shares[i,s]=0
            self.due[i,s]=100000
            self.sells[i,s]+=1
            self.sell_pending[i,s]=False

    def step(self,t,op,cl,flags,buy,risk,first=None,quality=None):
        # t is the exchange day of execution. Every signal is from t-1.
        self.ids+=1
        if first is None:first=self.ids==1
        B,S,BC,SC=(STRICT_BUY,STRICT_SELL,STRICT_BC,STRICT_SC) if self.strict else (BUY,SELL,BUY_C,SELL_C)
        can_buy=(flags&B)>0;can_sell=(flags&S)>0
        arm=buy&(t>=self.buy_after);warn=risk&(t>=self.sell_after)
        self.buy_after[arm]=np.broadcast_to(t+self.cap,self.shape)[arm]
        self.sell_after[warn]=np.broadcast_to(t+self.cap,self.shape)[warn]
        self.calls+=np.where(self.avoid,warn,arm)
        held=self.shares>0
        # When already in cash, new warnings cannot extend the predetermined break.
        off=self.avoid&warn&(held|first)
        self.skip_to[off]=np.broadcast_to(t+self.cap-1,self.shape)[off]
        self.sell_pending|=self.early&risk&held
        want_sell=held&(self.sell_pending|(self.avoid&(t<self.skip_to)))
        sell_open=want_sell&can_sell
        self.rejected+=want_sell&~can_sell
        self.early_exits+=self.early&sell_open&(t<=self.due)
        self.sell(sell_open,op)
        # At most one order per symbol per opening. A blocked ordinary entry is lost.
        restore=self.avoid&(self.skip_to>=0)&(t>self.skip_to)
        if self.check_recovery:
            if quality is None:raise ValueError("Prior close score is required")
            waiting=(self.skip_to>=0)&(t>self.skip_to-self.cap+self.lockdays)
            restore=np.where(self.dynamic,self.avoid&waiting&(quality>self.recovery),restore)
        initial=self.start&first&~off
        want_buy=~held&(initial|restore|arm)
        fill=want_buy&can_buy
        self.miss+=want_buy&~can_buy
        self.buy(fill,op)
        # A recovery entry completes the old warning. Do not sell the restored
        # shares on the next day just because the old 20-day date is still ahead.
        if self.check_recovery:self.skip_to[fill&restore&self.dynamic]=-1
        new=fill&~self.start
        self.due[new]=np.broadcast_to(t+self.cap-1,self.shape)[new]
        self.day_held=self.shares>0
        self.exposure+=self.day_held
        # Time exits at the predeclared close. Blocked orders continue at the next open.
        due=(t==self.due)&(self.shares>0)
        sell_close=due&((flags&SC)>0)
        self.rejected+=due&~sell_close
        self.sell(sell_close,cl)
        self.sell_pending|=due&~sell_close
        buyback=self.avoid&~self.dynamic&(t==self.skip_to)&(self.shares==0)
        allow=(flags&BC)>0
        self.miss+=buyback&~allow
        self.buy(buyback&allow,cl)
        value=self.cash+self.shares*cl*(1-self.fee)
        self.peak=np.maximum(self.peak,value)
        self.dd=np.minimum(self.dd,value/self.peak-1)
        return value

    def details(self,value):
        return dict(ret=value-1,dd=self.dd,exposure=self.exposure/self.ids,buys=self.buys,
                    sells=self.sells,blocked=self.rejected,miss=self.miss,signals=self.calls,
                    early=self.early_exits,held=self.shares>0)


def ranking(t,s,h,d):
    return {"A":h[t,s,0],"B":h[t,s,1],"C":h[t,s,2],"D":h[t,s,3],
            "Self":h[t,s,4],"Delta":d[t,s,0],"EMA":d[t,s,2]}


def cohort(q,p,h,yr,strict=False,delay=0):
    lo,hi=q.span("test")
    ix=np.flatnonzero(q.years==yr)
    at=max(lo,ix[0]-1);first=at+1+delay;end=ix[-1]
    names=np.flatnonzero(np.isfinite(h[at-lo,:,2]))
    valid=(p["flag"][first,names]&(STRICT_BUY if strict else BUY))>0
    ids=names[valid]
    paired=p["barrier"][end,ids]==p["barrier"][at,ids]
    # A questionable adjustment anywhere invalidates the complete pair for all rules.
    return at,first,end,ids[paired],dict(eligible=len(names),locked=int((~valid).sum()),uncertain=int((~paired).sum()))


def run(q,rules=RULES,fee=.001,strict=False,delay=0,name="accounts",collect=True,archive=None,
        signal_factory=None):
    lo,hi=q.span("test")
    p=panel();c=calendar(q)
    h,d=(load("history"),load("delta")) if archive is None else archive
    below=c.below.to_numpy();gate=c.gate.to_numpy(bool)
    curves=[];details=[];pool=[];labels=[r.label for r in rules]
    for yr in range(q.years[lo],q.years[hi-1]+1):
        start,first,end,s,notes=cohort(q,p,h,yr,strict,delay)
        sample=dict(year=yr,n=len(s),first=q.days[first],end=q.days[end],duration=end-first+1,**notes)
        book=Accounts(len(s),rules,fee,strict)
        decision=signal_factory() if signal_factory else position_signal
        for t in range(first,end+1):
            st=t-1-delay
            context=ranking(st-lo,s,h,d)
            a,b=decision(context,rules,below[st],gate[st])
            value=book.step(t,p["open"][t,s],p["close"][t,s],p["flag"][t,s],a,b,quality=context["C"])
            if collect:curves.append(pd.DataFrame(dict(year=yr,t=t,rule=labels,
                  nav=value.mean(1),held=(book.shares>0).mean(1))))
        np.testing.assert_allclose(value[0],p["close"][end,s]/p["open"][first,s]*(1-fee)/(1+fee),rtol=1.e-11)
        final=(p["flag"][end,s]&(STRICT_SC if strict else SELL_C))==0
        sample["last_unavailable"]=int(final.sum());pool.append(sample)
        f=book.details(value)
        for k,r in enumerate(rules):
            details.append(pd.DataFrame(dict(year=yr,s=s,rule=r.label,base=f["ret"][0],base_dd=f["dd"][0],
                common=np.isfinite(h[start-lo,s,4])&np.isfinite(d[start-lo,s,0]),
                last_unavailable=final,**{metric:x[k] for metric,x in f.items()})))
        print(name,yr,len(s),flush=True)
    table=pd.concat(details,ignore_index=True)
    if collect:
        pd.concat(curves,ignore_index=True).to_parquet(OUT/(name+"_path.parquet"),index=False)
        table.to_parquet(OUT/(name+".parquet"),index=False)
    save(pd.DataFrame(pool),name+"_pool")
    summary(table,rules,name)
    return table


def summary(table,rules,name):
    rows=[]
    scopes=[("all",table),("common",table[table.common]),("early",table[table.year<2022]),("late",table[table.year>=2022])]
    for group,a in scopes:
        for (yr,rule),d in a.groupby(["year","rule"]):
            gap=d.ret-d.base
            mask=(d.signals>0)&(abs(gap)>1.e-10)
            rows.append(dict(scope=group,year=yr,rule=rule,n=len(d),mean=d.ret.mean(),base=d.base.mean(),
                edge=gap.mean(),median=d.ret.median(),med_diff=gap.median(),beat=(gap>1.e-10).mean(),
                lose=(gap< -1.e-10).mean(),positive=(d.ret>0).mean(),affected=mask.mean(),
                conditional=(gap[mask]>0).mean(),draw=d.dd.mean(),base_draw=d.base_dd.mean(),
                improve_draw=(d.dd-d.base_dd).mean(),invest=d.exposure.mean(),calls=d.signals.mean(),
                bought=(d.buys>0).mean(),stopped=(d.sells>0).mean(),max_loss=(d.ret<-.20).mean(),
                turnover=(d.buys+d.sells).mean(),price_limit=(d.blocked>0).mean(),
                by_exposure=(d.ret-d.base*d.exposure).mean(),terminal_lock=(d.held&d.last_unavailable).mean()))
    y=pd.DataFrame(rows)
    save(y[y.scope=="all"],name+"_years")
    z=y.drop(columns=["year","n"]).groupby(["scope","rule"]).mean().reset_index()
    counts=y.groupby(["scope","rule"]).agg(years=("year","size"),pairs=("n","sum"),
               up=("edge",lambda a:int((a>1.e-10).sum()))).reset_index()
    z=z.merge(counts,on=["scope","rule"])
    save(z,name+"_summary")
    print(z.query("scope=='all' and rule in ['C_avoid','C_buy','C_early','Delta_avoid','C_b80','hold','b80']")[
          ["rule","mean","median","edge","beat","draw","invest","up"]].round(4).to_string(index=False))


if __name__=="__main__":
    run(Study())
