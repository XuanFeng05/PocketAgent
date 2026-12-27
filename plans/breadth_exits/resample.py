"""Sensitivity of linked drawdowns to the calendar mix; no simulated changes in entrants."""
from tape import H,OUT,np,pd,drawdown


def yearly(paths,sub):
    # Compress the complete within-year path by exactly composable statistics.
    out=[]
    for yr in range(sub.year.min(),sub.year.max()+1):
        dates=sub.loc[sub.year==yr,"event"].to_numpy()
        if not len(dates):
            year=np.ones((len(paths),1))
        else:
            z=1+paths[:,dates,:]
            start=np.cumprod(np.column_stack([np.ones(len(paths)),z[:,:-1,-1]]),axis=1)
            year=(z*start[:,:,None]).reshape(len(paths),-1)
        out.append([year[:,-1],np.minimum(1,year.min(1)),np.maximum(1,year.max(1)),drawdown(year,axis=1)])
    return np.asarray(out)


def join(years,ids):
    """Concatenate windows, carrying the previous high across calendar boundaries."""
    count=len(ids);rules=years.shape[2]
    dd=np.zeros((count,rules));wealth=np.ones_like(dd);peak=wealth.copy()
    for row in ids.T:
        end,low,high,loss=years[row].transpose(1,0,2)
        dd=np.maximum.reduce([dd,loss,1-(wealth/peak)*low])
        peak=np.maximum(peak,wealth*high)
        wealth*=end
    return dd,wealth


def main():
    bars=np.load(OUT/"daypaths.npz")
    keys=bars["keys"]
    path=bars["paths"]
    base=np.flatnonzero(keys=="hold20")[0]
    linked=pd.read_csv(OUT/"linked.csv").query("order=='low_first'")
    calendar=pd.read_csv(OUT/"events.csv")
    calendar["year"]=calendar.date.str[:4].astype(int)
    rows=[]
    for period in ("full","old","recent"):
        sub=calendar[calendar["is_"+period]]
        yy=yearly(path,sub)
        observed=linked[linked.period==period].set_index("rule").loc[keys]
        dd,wealth=join(yy,np.arange(len(yy))[None,:])
        assert np.allclose(dd[0],observed.drawdown) and np.allclose(wealth[0],observed.index_end)
        # Annual switches preserve all coincident stock labels and use common starts.
        rng=np.random.default_rng(42227+len(yy))
        k=len(yy)
        draws=10000
        a=rng.integers(k,size=(draws,(k+1)//2))
        indices=np.stack((a,(a+1)%k),axis=-1).reshape(draws,-1)[:,:k]
        samples=[];beats=[]
        for offset in range(0,draws,200):
            seq=indices[offset:offset+200]
            risk,end=join(yy,seq)
            samples.append(risk)
            beats.append(np.stack([end>end[:,base,None]+1e-8,risk<risk[:,base,None]-1e-8],axis=2))
        loss=np.vstack(samples)
        gain,safer=np.vstack(beats).transpose(2,0,1)
        low,med,high=np.quantile(loss,[.025,.5,.975],axis=0)
        for i,key in enumerate(keys):
            rows.append(dict(period=period,rule=key,draws=draws,observed=dd[0,i],
                lo=low[i],median=med[i],hi=high[i],under15=np.mean(loss[:,i]<=.15),
                higher=gain[:,i].mean(),lower=safer[:,i].mean(),both=(gain[:,i]&safer[:,i]).mean()))
        print(period,len(keys),flush=True)
    pd.DataFrame(rows).to_csv(OUT/"resample.csv",index=False)


if __name__=="__main__":main()
