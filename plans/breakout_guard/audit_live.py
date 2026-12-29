"""Independent forward-only state machines. Read the event ledger solely for comparison at the end."""
from guard_data import *


def forward(m,b,which):
    s=b.s;n=len(s);o=m.o;cl=m.c
    calc_close=which in ("close_vol","twin","triple")
    calc_wait=which in ("weak10","twin","triple")
    calc_early=which in ("severe","triple")
    shadow=np.zeros(n,bool);units=np.zeros(n);cash=np.ones(n);peak=cash.copy();dd=units.copy()
    blocked_until=np.full(n,-1,int);last=np.full(n,-100,int)
    route=np.zeros(n,int);cancelled=np.zeros(n,bool);failed_close=np.zeros(n,bool);early_allowed=shadow.copy()
    posdays=np.zeros(n,int);buys=posdays.copy();sells=posdays.copy();ledger=[]
    below=m.cal.below.to_numpy()
    for now in range(b.lo+1,b.hi):
        t=now-1;opening=o[now,s];close=cl[now,s]
        start=(b.first==now)
        c=m.rank(t,s)
        alert=(now>=b.first)&(now>=blocked_until)&(c<=FLOOR)
        blocked_until[alert]=now+20
        fresh=alert&shadow
        # Decisions set only from information known by the previous close.
        if fresh.any():
            w=np.flatnonzero(fresh);a=s[w]
            h=m.high(t,a);l=m.low(t,a)
            mid=.5*(h+l)
            gap=cl[t,a]-mid
            is_weak=gap< -1.e-6*cl[t,a]
            volume=m.q.f["vol"][a,t]
            market_weak=(below[t]>=.80)&(m.p["bias"][t,a]<0.)
            route[w]=np.where(calc_wait&market_weak,2,np.where(calc_close&is_weak&(volume>=3.),1,0))
            last[w]=now;cancelled[w]=False;failed_close[w]=False
        elapsed=now-last
        alive=elapsed<19
        restore=c>RESET
        cancelled|=restore&(((route==2)&(elapsed>0))|failed_close)
        own=units>0.
        # Opening instructions, decided before testing the opening flags.
        base_order=alive&shadow
        sell_order=own&alive&~cancelled&((base_order&(route==0))|((route==2)&(elapsed>=10))|failed_close)
        same=~shadow&(now>b.first)&restore
        scheduled=~own&same
        if calc_early and below[t]>=.90:
            scheduled|=~shadow&~own&early_allowed&(c>FLOOR)&(m.p["bias"][t,s]<0.)
        flags=m.flag[now,s]
        sell_ok=(flags&SELL)>0;buy_ok=(flags&BUY)>0
        base_exit=base_order&sell_ok
        base_enter=(start&~alert)|(same&buy_ok)
        initial_pause=start&alert
        leave=sell_order&sell_ok
        enter=(scheduled&buy_ok)|(start&~alert)
        assert not (leave&enter).any()
        # A not-yet-executed sale cannot be mistaken for an initial skip.
        if base_exit.any():
            early_allowed[base_exit]=(route[base_exit]==0)
        early_allowed[base_enter|initial_pause]=False
        shadow[base_exit]=False
        shadow[base_enter]=True
        last[base_enter]=-100
        failed_close[base_enter]=False
        if leave.any():
            cash[leave]=units[leave]*opening[leave]*(1-FEE)
            units[leave]=0.
        if enter.any():
            units[enter]=cash[enter]/(opening[enter]*(1+FEE))
            cash[enter]=0.
        posdays+=units>0
        auction=base_exit&(route==1)
        close_exit=auction&((flags&SELL_C)>0)
        failed_close[auction]=~close_exit[auction]
        if close_exit.any():
            cash[close_exit]=units[close_exit]*close[close_exit]*(1-FEE)
            units[close_exit]=0.
        buys+=enter;sells+=leave|close_exit
        val=cash+units*close*(1-FEE)
        peak=np.maximum(peak,val);dd=np.minimum(dd,val/peak-1.)
        for action,take in [(1,enter&~start),(-1,leave),(-2,close_exit)]:
            if take.any():ledger.extend(zip(s[take].tolist(),[now]*take.sum(),[action]*take.sum()))
    return pd.DataFrame(dict(s=s,ret=val-1.,dd=dd,invest=posdays/(b.hi-b.first),buys=buys,sells=sells)),ledger


def verify(m,b,rule):
    a,executed=forward(m,b,rule)
    u=pd.read_parquet(OUT/"full/trades.parquet",filters=[("rule","=",rule)]).sort_values("s")
    errors=[]
    for col in ["s","ret","dd","invest","buys","sells"]:
        errors.append(np.abs(a[col].to_numpy()-u[col].to_numpy()).max())
        np.testing.assert_allclose(a[col],u[col],rtol=1.e-10,atol=1.e-11,err_msg=col)
    rec=pd.read_parquet(OUT/"full/ledgers.parquet",filters=[("policy","=",rule)])
    assert np.array_equal(rec.s,b.tape.s)
    wanted=[]
    for z in rec[rec.out<rec.back].itertuples():
        if not b.tape.initial.iat[z.Index]:wanted.append((z.s,z.out,-2 if z.close else -1))
        if z.back<b.hi:wanted.append((z.s,z.back,1))
    assert sorted(executed)==sorted(wanted)
    return dict(rule=rule,errors=float(max(errors)),orders=len(executed),accounts=len(a))


if __name__=="__main__":
    with study_command(OUT):
        m=Market();b=reference(m,"full")
        results=[]
        for label in ["base","close_vol","weak10","twin","severe","triple"]:
            report=verify(m,b,label);print(report,flush=True);results.append(report)
        save(pd.DataFrame(results),"daily_audit")
