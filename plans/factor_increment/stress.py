"""Post-selection checks. Pair time blocks across baseline and intervention before aggregating."""
from factor_replay import *
from pair_data import SHORT_OK
from realtime import STRESS
from efi_stats import blocks

EXTRA={1:["market_down","market_dual","market_low","market_discount","prior_022","amount_shock",
     "origin_original","origin_plus","pulse_first","menu_buy_disperse","priority_buy_tail"],
       -1:["origin_original","amount_two","amount_repeat","amount_three","prior_057","pulse_soon",
           "mom12_1","menu_sell_latest_extreme","ict_1_gap5"]}


def selected_rules():
    summary=read("tests");items=lock()
    test=summary[summary.support&summary.aligned&(summary.holm<.05)]
    positive=set(zip(test.side,test.key))
    chosen=[a for a in items if a.keep>=0 and ((a.side,a.key) in positive or a.key in EXTRA[a.side])]
    return chosen


def time_boot(n,window,draws=4000,seed=521081):
    rng=np.random.default_rng(seed+window)
    b=int(np.ceil(n/window))
    start=rng.integers(0,n-window+1,size=(draws,b));end=start+window
    end[:,-1]-=b*window-n
    def sample(y):
        acc=np.r_[0.,np.cumsum(y)]
        return np.sum(acc[end]-acc[start],axis=1)
    return sample


def ratio_interval(raw,exposed,cluster,weight,code=None):
    def values(mask):
        arr=np.bincount(cluster[mask],weights=raw[mask],minlength=weight)
        count=np.bincount(cluster[mask],minlength=weight)
        return arr,count
    base,new=exposed
    a,b=values(base);c,d=values(new)
    return a,b,c,d


def compare_draws(series,sampler):
    p,c,r,n=[sampler(x) for x in series]
    valid=(n>0)&(c>0)
    delta=r[valid]/n[valid]-p[valid]/c[valid]
    edge=(r[valid]-p[valid])/c[valid]
    if not len(delta):return dict(draws=0)
    bounds=np.quantile(delta,[.025,.975]);total=np.quantile(edge,[.025,.975])
    return dict(draws=int(valid.sum()),lo=bounds[0],hi=bounds[1],fixed_lo=total[0],fixed_hi=total[1],
             positive=(delta>0).mean(),fixed_positive=(edge>0).mean())


def make_masks(q,legs,v,rules,quote=False):
    allowed=admit(legs,v,rules)
    if quote:
        loc=legs.s.to_numpy()*q.T+legs.entry.to_numpy()
        rejected=(legs.side.to_numpy()==-1)&((q.flat["flag"][loc]&SHORT_OK)==0)
        allowed[rejected]=False
    return engine(legs,allowed,q)


def intervention(q,x,v,rules):
    scenarios=[];years=[];confidence=[];controls=[]
    for name in ["normal","quote","strict","closed","clear","cost30"]:
        legs=compute(q,x,"test",STRESS,False) if name=="strict" else load_legs("test")
        taken=make_masks(q,legs,v,rules,name=="quote")
        lo,hi=q.span("test");n=hi-lo
        stock=legs.s.to_numpy();t=legs.signal.to_numpy()
        raw=legs.net.to_numpy()
        if name=="cost30":
            ratio=legs.ratio.to_numpy()
            raw=np.where(legs.side==1,profit(1,ratio,.003),profit(-1,ratio,.003))
        good=np.isfinite(raw)
        if name=="closed":good&=legs.status.to_numpy()=="closed"
        if name=="clear":good&=(legs.jump.to_numpy()==0)&(legs.stuck.to_numpy()==0)&q.stocks.metadata.to_numpy()[stock]
        for j,a in enumerate(rules,1):
            use=good&(legs.side.to_numpy()==a.side)
            base=taken[:,0]&use
            active=taken[:,j]&use
            if not active.any():continue
            meta=dict(key=a.key,side=a.side,keep=a.keep)
            values=raw[active];old=raw[base]
            scenarios.append(dict(**meta,scenario=name,base=len(old),n=len(values),
                  ref=old.mean(),ret=values.mean(),lift=values.mean()-old.mean(),
                  win=(values>1.e-12).mean(),win_lift=(values>1.e-12).mean()-(old>1.e-12).mean(),
                  p05=np.quantile(values,.05),loss100=(values<=-1.).sum(),
                  contribution=(values.sum()-old.sum())/len(old)))
            if name!="normal":continue
            for y in np.unique(q.years[lo:hi]):
                at=q.years[t]==y
                left=raw[base&at];right=raw[active&at]
                if not len(left):continue
                years.append(dict(**meta,year=y,base=len(left),n=len(right),net=right.mean() if len(right) else np.nan,
                         ref=left.mean(),lift=right.mean()-left.mean() if len(right) else np.nan,
                         after_removal=raw[active&~at].mean()-raw[base&~at].mean(),
                         change=(right.sum()-left.sum())/len(left),delta_sum=right.sum()-left.sum()))
            for metric,payload in [("return",raw),("win",(raw>1.e-12).astype(float))]:
                series=ratio_interval(payload,(base,active),t-lo,n)
                for window in [60,120,250]:
                    confidence.append(dict(**meta,metric=metric,cluster=str(window),**compare_draws(series,time_boot(n,window))))
                # Resample stocks with replacement, keeping all trades for a stock together.
                s,cluster=np.unique(stock,return_inverse=True)
                by_name=ratio_interval(payload,(base,active),cluster,len(s))
                rng=np.random.default_rng(751)
                agg=[[] for _ in range(4)]
                for _ in range(10):
                    draw=rng.integers(0,len(s),(150,len(s)),dtype="i4")
                    for source,dest in zip(by_name,agg):dest.append(source[draw].sum(axis=1))
                confidence.append(dict(**meta,metric=metric,cluster="stock",**compare_draws(
                    [np.concatenate(v) for v in agg],lambda a:a)))
            # Single largest change from omitting any 60 consecutive signal dates.
            a0,b0,a1,b1=ratio_interval(raw,(base,active),t-lo,n)
            def skipped(a):
                p=np.r_[0.,a.cumsum()]
                return a.sum()-p[60:]+p[:-60]
            delta=safe(skipped(a1),skipped(b1))-safe(skipped(a0),skipped(b0))
            k=int(np.nanargmin(delta));z=int(np.nanargmax(delta))
            controls.append(dict(**meta,drop_start=q.days[lo+k],drop_end=q.days[lo+k+59],
                  low=delta[k],high=delta[z],drop_change=(skipped(a1)[k]-skipped(a0)[k])/skipped(b0)[k]))
        print(name,len(scenarios),flush=True)
    for title,rows in [("scenarios",scenarios),("trade_years",years),("uncertainty",confidence),("leave60",controls)]:
        save(pd.DataFrame(rows),title)
    print(pd.DataFrame(confidence).query("metric=='return' and cluster=='120'")[["side","key","lo","hi","fixed_lo","fixed_hi"]].round(5).to_string(index=False))


if __name__=="__main__":
    q,x=inputs()
    intervention(q,x,features()[1],selected_rules())
