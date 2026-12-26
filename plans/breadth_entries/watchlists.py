"""How often can the dual signal actually be used on a preselected ticker?

Resample a watchlist ONCE at the start of each period from then-eligible names.
No replenishing stopped names and no choosing entrants from the future.
"""
from archive import np,pd,OUT,Market,HORIZONS
from market import market,anchors
from engine import Study,dates
from dense import picks
from session_limits import guard
from dispersion import draw
import sys

SIZES=[1,5,10,20,50,100,200]
REPS=50000


def trace(s,era):
    m=s.m
    l,r=dates(m,era)
    ts=anchors(s.f,l,r,20,0,"dual")
    records=[]
    k=len(ts)
    states=np.zeros((k,len(m.names),7),float)
    for j,t in enumerate(ts):
        a=m.bar[t]
        z=picks(m,t)
        x=z["discount_q"]
        q=s.mark(t,20)
        keep=x&q.ok
        states[j,:,0]=a["valid"]
        states[j,:,1]=z["normal"]
        states[j,:,2]=x
        states[j,:,3]=keep
        states[j,:,4]=keep&(q.ret>0)
        states[j,:,5]=q.carry*x
        states[j,:,6]=np.where(keep,q.ret-q.market,0)
        records.append(dict(period=era,date=m.days[t],candidates=x.sum(),priced=keep.sum(),pool=z["normal"].sum(),
                      available=(a["valid"]>0).sum(),since_previous=t-(ts[j-1] if j else l),
                      calendar_days=(m.dates[t]-m.dates[ts[j-1] if j else l]).days))
    s.mark.cache_clear()
    date=pd.DataFrame(records)
    frame=pd.DataFrame(states.sum(0),columns=["eligible","pool","proposed","priced","wins","net_sum","total_excess"])
    frame["period"]=era
    frame["symbol"]=m.names
    frame["start_ready"]=m.bar[l]["valid"]>0
    frame["winrate"]=frame.wins/frame.priced.replace(0,np.nan)
    frame["mean"]=frame.net_sum/frame.proposed.replace(0,np.nan)
    frame["mean_excess"]=frame.total_excess/frame.priced.replace(0,np.nan)
    start_ready=np.flatnonzero(frame.start_ready.to_numpy())
    return date,frame,states[:,start_ready,:],start_ready,ts,l,r


def simulate(era,states,ts,l,r):
    rng=np.random.default_rng(7260707+len(ts))
    n=states.shape[1]
    batches={k:[] for k in SIZES if n>=k}
    def aggregate(sub):
        z=sub[:,:,2]
        y=sub[:,:,5]
        prices=np.divide(y,z,out=np.zeros_like(y),where=z>0)
        count=(z>0).sum(1)
        avg=prices.sum(1)/np.maximum(count,1)
        span=np.diff(np.sort(np.where(z>0,np.array(ts)[None,:],l),axis=1,kind="stable",
                           ),axis=1,prepend=l,append=r-1).max(1)
        return np.column_stack([count,z.sum(1),prices.mean(1),avg,span,prices.min(1)])
    batches[1].append(aggregate(states.transpose(1,0,2)))
    for j in range(0,REPS,128):
        guard()
        size=min(REPS-j,128)
        order=draw(rng,n,max(batches),size)
        sums=np.zeros((size,len(ts),states.shape[2]))
        k0=0
        for k in sorted(batches):
            if k==1:continue
            sums+=states[:,order[:,k0:k],:].sum(2).transpose(1,0,2)
            batches[k].append(aggregate(sums))
            k0=k
    results=[]
    for k in batches:
        data=np.vstack(batches[k])
        c,ins,inc,act,span,loss=data.T
        results.append(dict(period=era,watchlist=k,replicates=len(data),eligible=n,dates=len(ts),
           zero=(c==0).mean(),once=(c<=1).mean(),mean_dates=c.mean(),median_dates=np.median(c),
           q10_dates=np.quantile(c,.1),q90_dates=np.quantile(c,.9),mean_names=ins.mean(),
           average_carry=inc.mean(),if_signal=act[c>0].mean(),positive=(inc>0).mean(),
           positive_if_signal=(inc[c>0]>0).mean(),median_idle=np.median(span),q90_idle=np.quantile(span,.9),
           worst10=np.quantile(loss,.1),worst_median=np.median(loss)))
    return results


def main():
    s=Study()
    frames=[];calendar=[];results=[]
    for period in ("full","old","recent","early","late"):
        a,b,c,_,ts,l,r=trace(s,period)
        frames.append(b);calendar.append(a)
        results.extend(simulate(period,c,ts,l,r))
        print(period,"completed",flush=True)
    pd.concat(frames).to_csv(OUT/"stock_frequency.csv",index=False)
    pd.concat(calendar).to_csv(OUT/"signal_spacing.csv",index=False)
    pd.DataFrame(results).to_csv(OUT/"watchlists.csv",index=False)


if __name__=="__main__":main()
