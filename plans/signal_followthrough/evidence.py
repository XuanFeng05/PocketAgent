"""Paired market-day and year uncertainty. Report both selected and unsuccessful variants."""
from frozen import np,pd,OUT,Tape,load_batch,save,read,MODES,SHORT_OK
from pair_data import ANCHOR
from follow import CAT,all_outcomes
from fixed_comparison import periods,focus
from catalogue import BASE
from inference import rademacher

REPORT={1:["L20","until_26","L40","L60","keep_recent_high_60","lost26_trend_40","keep_under_40",
           "keep_under_60","long_soft10_40","recover0_30","recover0_40","recover0_60","recover5_40",
           "recover5_60","recover10_40","keep_strong_40"],
       -1:["S60","S20","S40","sprofit10","sprofit15","sprofit20","sprofit30","clock_lose_20","clock_high_20",
           "combine10_30","cstop30","ceil20","net20_40","net20_50","net20_60","net15_60","screen_notdual_50","admit_notdual"]}
PAIRS={1:[("recover0_60","until_26"),("recover0_60","keep_under_60"),
             ("recover5_60","until_28"),("keep_under_40","until_26")],
       -1:[("sprofit20","S40"),("net20_40","sprofit20"),("net15_60","S40")]}


def chain_ci(mat,k,draws=10000):
    # Column 0 = number of observations, remaining columns = sums of differences.
    n=len(mat)
    rng=np.random.default_rng(81819+k+n)
    starts=rng.integers(n,size=(draws,(n+k-1)//k))
    length=np.full(starts.shape[1],k)
    length[-1]=n-(len(length)-1)*k
    c=np.vstack([np.zeros((1,mat.shape[1])),np.cumsum(np.vstack([mat,mat]),axis=0)])
    # Avoid a large 3D temporary.
    total=np.zeros((draws,mat.shape[1]))
    for col,val in zip(starts.T,length):
        total+=c[col+val]-c[col]
    t=total[total[:,0]>0]
    ci=np.quantile(t[:,1:]/t[:,[0]],[.025,.975],axis=0)
    return ci,len(t)


def aggregate(t,values,lo,hi):
    i=t-lo;size=hi-lo
    return np.stack([np.bincount(i,minlength=size)]+[np.bincount(i,weights=v,minlength=size) for v in values],axis=1)


def rate(x,mask):
    return x[mask].mean() if mask.any() else np.nan


def compare(side,tape,b,key,a,refname,ref,period,mask):
    t=b["t"][mask]
    lower,upper=tape.periods[period] if period!="test" else (tape.periods["middle"][0],tape.periods["full"][1])
    def difference(col,fn=lambda x:x):
        return fn(a[col][mask]).astype(float)-fn(ref[col][mask]).astype(float)
    gain=difference("net")
    risk=difference("mae",lambda x:x<=-.20)
    loss=difference("net",lambda x:x<=-.20)
    win=difference("net",lambda x:x>1.e-12)
    cost=difference("days")
    data=aggregate(t,[gain,risk,loss,win,cost],lower,upper-60)
    active=data[:,0]>0
    day_values=data[active,1]/data[active,0]
    annual=tape.days[t].astype("datetime64[Y]").astype(int)
    exclude=[gain[annual!=y].mean() for y in np.unique(annual) if (annual!=y).any()]
    own_s=b["s"][mask]
    unique=np.unique(own_s)
    ticker_sum=np.bincount(own_s,weights=gain)[unique]
    ticker_count=np.bincount(own_s)[unique]
    result=[]
    for k in [120,250]:
        ci,draws=chain_ci(data,k)
        meta=dict(side=side,period=period,key=key,refkey=refname,n=len(gain),dates=int(active.sum()),
               dates_hit=int((np.abs(day_values)>1e-10).sum()),k=k,trials=draws,
               delta=gain.mean(),per_day=day_values.mean(),per_ticker=np.mean(ticker_sum/ticker_count),
               omit_year=min(exclude,default=None),omit_day=np.min((gain.sum()-data[active,1])/(len(gain)-data[active,0])),
               omit_stock=np.min((gain.sum()-ticker_sum)/(len(gain)-ticker_count)),
               risk=risk.mean(),loss20=loss.mean(),win=win.mean(),days=cost.mean())
        for j,col in enumerate(["gain","risk","loss","win","days"]):
            meta[col+"_lo"]=ci[0,j];meta[col+"_hi"]=ci[1,j]
        result.append(meta)
    return result


def year_test(tape,b,arr,side,period,mask):
    years=tape.days[b["t"][mask]].astype("datetime64[Y]").astype(int)+1970
    slots=years-years.min()
    ref=arr[BASE[side]]
    tests=[];tags=[]
    for key,a in arr.items():
        if key==BASE[side]:continue
        for name,v in [("ret",a["net"]-ref["net"]),
             ("risk",(a["mae"]<=-.20).astype(float)-(ref["mae"]<=-.20)),
             ("win",(a["net"]>1.e-12).astype(float)-(ref["net"]>1.e-12))]:
            tests.append(np.bincount(slots,weights=v[mask]))
            tags.append((key,name,v[mask].mean()))
    sums=np.stack(tests,axis=1)
    p,adj=rademacher(sums)
    return [dict(side=side,period=period,key=k,metric=stat,delta=delta,p=p[i],adjusted=adj[i],
          n_tests=len(tags),years=len(np.unique(years)),active_years=int((abs(sums[:,i])>1e-10).sum()),
          positive_years=int((sums[:,i]>1e-10).sum())) for i,(k,stat,delta) in enumerate(tags)]


def stress(tape,b,a,ref,key,period,mask,side):
    # Exclude no records from the primary comparison. All restricted sets are diagnostics.
    meta=b.df.metadata.to_numpy()
    close=b["q"][:,60]
    clean=(~b.df.jump60.to_numpy())&meta
    tradable=(b["flags"][:,1]&SHORT_OK)>0
    choices={"all":mask,"metadata":mask&clean,"all60":mask&b["q"][:,1:].all(axis=1),
             "has_end":mask&close,"calendar":mask&((b["sig"][:,0]&ANCHOR)>0) if side==1 else mask&tradable,
             "exclude15":mask&~np.char.startswith(tape.days[b["t"]],"2015"),
             "exclude24":mask&~np.char.startswith(tape.days[b["t"]],"2024")}
    out=[]
    for policy,u in choices.items():
        if not u.any():continue
        y=a["net"][u];z=ref["net"][u]
        # A simple opportunity-cost sensitivity: charge 6% p.a. pro rata,
        # or add one-sided costs only to exits changed by the alternative.
        incremental=(a["days"][u].astype(float)-ref["days"][u].astype(float))*.06/250
        affected=(a["day"][u]!=ref["day"][u])|(a["sale"][u]!=ref["sale"][u])
        slip=.002*a["ratio"][u]*a["entered"][u]*affected
        out.append(dict(side=side,key=key,period=period,sample=policy,n=len(y),base=z.mean(),ret=y.mean(),
            win=(y>1.e-12).mean(),loss=(y<=-.2).mean(),risk=(a["mae"][u]<=-.2).mean(),
            delta=(y-z).mean(),delta_carry=(y-z-incremental).mean(),delta_slip=(y-z-slip).mean(),
            raw_hard=(ref["mae"][u]<=-1).sum(),hard=(a["mae"][u]<=-1).sum(),
            stale=int(a["marked"][u].sum()),blocked=int(a["blocked"][u].sum())))
    return out


def main():
    tape=Tape();tests=[];cis=[];stress_rows=[]
    for side in (1,-1):
        b=load_batch(side);arr=all_outcomes(side)
        for period,mask in periods(b,tape).items():
            if period in ("full","test","old"):tests+=year_test(tape,b,arr,side,period,mask)
            if period not in ("full","test","old","late","recent"):continue
            for key in REPORT[side]:
                if key==BASE[side]:continue
                cis+=compare(side,tape,b,key,arr[key],BASE[side],arr[BASE[side]],period,mask)
                stress_rows+=stress(tape,b,arr[key],arr[BASE[side]],key,period,mask,side)
            for key,ref in PAIRS[side]:cis+=compare(side,tape,b,key,arr[key],ref,arr[ref],period,mask)
            print(side,period,len(cis),flush=True)
    save(pd.DataFrame(tests),"joint")
    save(pd.DataFrame(cis),"blocks")
    save(pd.DataFrame(stress_rows),"stress")
    print(pd.DataFrame(cis).query("period=='full' & k==120 & key in ['recover0_60','recover0_40','keep_under_40','net20_40','sprofit20']")[
       "key refkey n delta gain_lo gain_hi omit_day omit_year win risk loss20".split()].round(5).to_string(index=False))


if __name__=="__main__":main()
