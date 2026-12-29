"""Compare policies on the same original shadow book. Every price test is evaluated at a close."""
from guard_data import *


def sale_log(m,b,order,back,fee=FEE):
    """How many shares we own at the common endpoint, relative to just holding."""
    d=b.tape
    opened=order<back
    o=b.quote(m,order)
    i=b.quote(m,back)
    k=np.log((1-fee)/(1+fee))
    charge=(back<b.hi).astype(int)-d.initial.to_numpy().astype(int)
    return np.where(opened,np.log(o/i)+charge*k,0.)


@dataclass
class Plan:
    name:str
    out:np.ndarray
    back:np.ndarray
    chosen:np.ndarray
    delta:np.ndarray
    log:np.ndarray
    change:np.ndarray
    action:str
    # The same treatment extended to all alerts, for matching after the fact.
    all_delta:np.ndarray | None = None
    at_close:np.ndarray | None = None
    slippage:float = 0.


def make(m,b,name,order=None,back=None,mask=None,fee=FEE,action="base",close=None,slip=0.):
    d=b.tape
    s0=d.sold.to_numpy();b0=d.back.to_numpy()
    raw=sale_log(m,b,s0,b0,fee)
    if order is None:order=s0
    if back is None:back=b0
    if mask is None:mask=~d.initial.to_numpy()
    mask=np.asarray(mask,bool)&~d.initial.to_numpy()
    order=np.minimum(np.asarray(order),back)
    all_delta=sale_log(m,b,order,back,fee)-raw
    marked=np.zeros(len(order),bool) if close is None else np.asarray(close,bool)&(order<back)
    opening=b.quote(m,order)
    forced=opening.copy()
    if marked.any():
        forced[marked]=m.c[order[marked],d.s.to_numpy()[marked]]*(1-slip)
        all_delta[marked]+=np.log(forced[marked]/opening[marked])
    out=np.where(mask,order,s0)
    end=np.where(mask,back,b0)
    value=np.where(mask,all_delta,0.)
    change=np.where(out<end,b.quote(m,end)/np.where(mask,forced,b.quote(m,s0))-1.,0.)
    assert ((out>=s0)&(end<=b0)&(out<=end)).all()
    return Plan(name,out,end,mask,value,value+raw,change,action,all_delta,marked&mask,slip)


def closing_orders(m,b,force_next=None):
    """Plan at t close. If the original open is saleable, sell at that day's auction.

    Failure to exit there postpones to an eligible opening. Never wait beyond the
    original deadline. A shadow resumption that coincides with the fallback cancels it.
    """
    from pair_data import STRICT_SC
    d=b.tape;s=d.s.to_numpy();t=d.sold.to_numpy();r=d.back.to_numpy()
    free=(m.flag[t,s]&(STRICT_SC if b.strict else SELL_C))>0
    if force_next is not None:free&=~force_next
    due=np.where(free,t,r).copy()
    pending=~free
    for k in range(1,19):
        day=t+k
        idx=np.flatnonzero((day<d.signal.to_numpy()+20+b.delay)&(day<b.hi)&pending)
        if not len(idx):break
        # A recovery instruction cancels the pending order before the opening,
        # even if the shadow repurchase ultimately cannot be filled at that open.
        recover=m.rank(day[idx]-1-b.delay,s[idx])>RESET
        pending[idx[recover]]=False
        ready=idx[~recover]
        filled=ready[(m.flag[day[ready],s[ready]]&(STRICT_SELL if b.strict else SELL))>0]
        due[filled]=day[filled];pending[filled]=False
    assert np.all(due<=r)
    return due,free


def defer(m,b,kind,cap,*,anchor=None):
    """If selected, postpone from t+1 to t+1+cap at most, or until the first failure.
    Cancel a postponed sale on a recovery close. Locked exits remain queued up to the
    original time limit. No later quote is used to test a previous close.
    """
    if cap not in range(1,19):raise ValueError(cap)
    d=b.tape;s=d.s.to_numpy();t=d.signal.to_numpy();end=d.back.to_numpy()
    if kind=="skip":return end.copy()
    if kind=="now":return d.sold.to_numpy().copy()
    # A failure at close t+j can only be acted upon on t+j+1 or later.
    earliest=np.full(len(s),cap,int)
    peak=m.c[t,s].copy()
    base=m.c[t,s];atr=m.atr(t,s)
    if kind!="fixed":
        for k in range(1,cap):
            u=np.minimum(t+k,b.hi-1)
            c=m.c[u,s];peak=np.maximum(peak,c)
            if kind=="red":drop=c<m.c[u-1,s]
            elif kind=="weak":drop=(c<m.c[u-1,s])|(c<m.o[u,s])
            elif kind=="flat":drop=c<base
            elif kind=="low":drop=c<m.low(u-1,s)
            elif kind=="lock":drop=((m.flag[u,s]&(VALID|JUMP|BUY_C))!=VALID)
            elif kind=="hold":drop=c<np.maximum(base-.5*atr,anchor)
            elif kind=="trail":drop=c<peak-atr
            elif kind=="ma5":
                avg=sum(m.c[u-j,s] for j in range(5))/5.
                drop=c<avg
            else:raise ValueError(kind)
            earliest=np.where((earliest==cap)&drop&m.valid(u,s),k,earliest)
    sale=end.copy();open_order=np.ones(len(s),bool)
    for k in range(1,19):
        # The original recovery decision is known before an opening, even on a locked day.
        x=t+k+1+b.delay
        active=open_order&(x<end)&(x<b.hi)
        if not active.any():break
        ix=np.flatnonzero(active)
        recover=m.rank(t[ix]+k,s[ix])>RESET
        open_order[ix[recover]]=False
        due=ix[~recover&(earliest[ix]<=k)]
        allowed=(m.flag[x[due],s[due]]&(STRICT_SELL if b.strict else SELL))>0
        take=due[allowed];sale[take]=x[take];open_order[take]=False
    return sale


def advance(m,b,kind):
    """Optional return after a sale. A new risk alert cannot be counted as a return."""
    d=b.tape;s=d.s.to_numpy();t=d.sold.to_numpy();signal=d.signal.to_numpy()
    base=d.back.to_numpy();back=base.copy();level=m.o[t,s]
    broad=m.cal.below.to_numpy();asc=m.cal.inc.to_numpy()
    panic=pd.Series(broad).shift(1).rolling(5).max().to_numpy()>=.80
    if kind=="thaw":days=np.flatnonzero(panic&(asc>=.8))
    elif kind=="severe":days=np.flatnonzero(broad>=.9)
    elif kind=="plain":days=np.flatnonzero(asc>=.8)
    else:days=np.arange(b.lo+1,b.hi-1)
    for today in days[(days>b.lo)&(days+1+b.delay<b.hi)]:
        entry=today+1+b.delay
        waiting=(t<=today)&(back>entry)&~d.initial.to_numpy()
        if not waiting.any():continue
        w=np.flatnonzero(waiting);a=s[w]
        ok=m.valid(today,a)&((m.flag[entry,a]&(STRICT_BUY if b.strict else BUY))>0)
        rank=m.rank(int(today),a)
        good=ok&(rank>FLOOR)
        c=m.c[today,a]
        if kind in ("thaw","plain"):
            good&=m.valid(today-1,a)&m.valid(today-5,a)&(c>m.c[today-1,a])
            good&=c/m.c[today-5,a]>m.index[today]/m.index[today-5]
        elif kind=="severe":
            good&=m.p["bias"][today,a]<0
        elif kind in ("basic1","basic2"):
            good=ok&(c>level[w]+m.atr(signal[w],a)*int(kind[-1]))
        else:raise ValueError(kind)
        back[w[good]]=entry
    return back


def paired_stats(tape,base,plan,mask=None):
    """Positive values of protection and damage are comparable log-share magnitudes."""
    eligible=~tape.initial.to_numpy()&tape.closed.to_numpy()
    if mask is not None:eligible&=np.asarray(mask)
    a=base.log[eligible];z=plan.log[eligible];r=base.change[eligible];w=plan.change[eligible]
    def frac(x,y):return float(x/y) if y else np.nan
    def neg(x):return np.maximum(0.,-x)
    def pos(x):return np.maximum(0.,x)
    protect=pos(a);damage=neg(a)
    spared=np.minimum(damage,neg(z))
    delta=z-a
    active=np.abs(delta)>1.e-10
    sel=plan.chosen[eligible]
    kept=np.minimum(protect,pos(z))
    row=dict(n=len(z),chosen=int(sel.sum()),changed=int(active.sum()),better=int((delta>1.e-10).sum()),
          worse=int((delta< -1.e-10).sum()),cross_total=delta.sum(),avg_log=delta.mean(),
          active_log=frac(delta.sum(),active.sum()),chosen_log=frac(delta.sum(),sel.sum()),
          base_pain=damage.sum(),pain=neg(z).sum(),base_shelter=protect.sum(),shelter=pos(z).sum(),
          pain_reduction=frac(damage.sum()-neg(z).sum(),damage.sum()),
          recovered=frac(damage.sum()-spared.sum(),damage.sum()),
          protection=frac(kept.sum(),protect.sum()),total_protection=frac(pos(z).sum(),protect.sum()),
          base_good=int((a>0).sum()),net_good=int((z>1.e-10).sum()),
          skipped=int((plan.out[eligible]>=plan.back[eligible]).sum()))
    for p in [10,20,50]:
        v=.01*p;hit=r>=v-1.e-10;drop=r<=-v+1.e-10
        aft=w>=v-1.e-10;down=w<=-v+1.e-10
        row.update({f"up{p}_before":int(hit.sum()),f"up{p}":int(aft.sum()),
           f"up{p}_new":int((aft&~hit).sum()),f"up{p}_saved":int((hit&~aft).sum()),
           f"down{p}_before":int(drop.sum()),f"down{p}":int(down.sum()),
           f"down{p}_lost":int((drop&~down).sum()),
           f"keep{p}":frac((drop&down).sum(),drop.sum())})
    return row
