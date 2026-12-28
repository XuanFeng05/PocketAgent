"""Diagnostics for today's volume/price, stock mix, repeated alerts and threshold fragility."""
from efi_events import *
from efi_stats import contrast,hac,safe,blocks
from reviewed_actions import EVENTS as ACTIONS


def take(q,events_,period,side,h):
    lo,hi=q.span(period)
    j=H.index(h)
    use=(events_["t"]>=lo)&(events_["code"]*side>0)&clock(events_,side,j,hi)
    return events_[use]


def collect(t,y,n):
    return np.stack([np.bincount(t,weights=g,minlength=n) for g in [None,y,y>1.e-12]],axis=1)


def two_groups(t,y,n,left,right,meta):
    l=collect(t[left],y[left],n);r=collect(t[right],y[right],n)
    assert not np.any(left&right)
    return [dict(**meta,metric=label,**contrast(l,r,i,meta["horizon"])[0])
               for i,label in [(1,"ret"),(2,"win")]]


def att(t,y,n,d,fields):
    """Within exact day / coarsened covariate cells. Weight controls by treated count, dates equally."""
    key=t.astype("i8")
    for v,size in fields:key=key*size+v
    _,cell=np.unique(key,return_inverse=True)
    yes=cell[d];no=cell[~d]
    groups=int(cell.max()+1)
    m=np.bincount(no,minlength=groups)
    ok=m[yes]>0
    left_y=y[d][ok];left_t=t[d][ok]
    right_y=y[~d]
    left=collect(left_t,left_y,n)
    control=[left[:,0]]
    for a in [right_y,right_y>1.e-12]:
        sums=np.bincount(no,weights=a,minlength=groups)
        paired=sums[yes[ok]]/m[yes[ok]]
        control.append(np.bincount(left_t,weights=paired,minlength=n))
    right=np.stack(control,axis=1)
    return left,right


def demean(t,s,x):
    """FWL residual of treatment/outcome on stock and signal-date fixed effects."""
    v=np.asarray(x,dtype=float).copy()
    for _ in range(60):
        for k in (s,t):
            weights=np.bincount(k,weights=v)
            count=np.bincount(k)
            v-=np.divide(weights,count,out=np.zeros_like(weights),where=count>0)[k]
        if np.max(np.abs(np.bincount(s,weights=v)))<2.e-8:break
    return v


def two_way(t,s,y,d,n,h):
    z=demean(t,s,d)
    denom=np.sum(z*z)
    output=[]
    for metric,v in [("ret",y),("win",y>1.e-12)]:
        resid=demean(t,s,v)
        beta=np.sum(z*resid)/denom
        score=np.bincount(t,weights=z*(resid-beta*z),minlength=n)
        pseudo=beta+n*score/denom
        item=hac(pseudo,max(h*2,20))
        assert abs(item["diff"]-beta)<1e-9
        output.append(dict(metric=metric,model="stock_and_date",n=len(t),treated=int(d.sum()),
               matched=int(d.sum()),share=1.,**item))
    return output


def matched(q,r,side,h,period,key):
    lo,hi=q.span(period);n=hi-lo-h
    ix=np.abs(r["code"])>=(3 if key=="half_vs_slow" else 1)
    a=r[ix]
    t=a["t"].astype(int)-lo
    d=(abs(a["code"])==4)
    y=side*a["ret"][:,H.index(h)]
    stock=a["s"]
    market=q.stocks.board.to_numpy()[stock]
    move=np.searchsorted([-.05,-.02,-.01,-.0025,-.000001,.000001,.0025,.01,.02,.05],a["move"])
    position=np.searchsorted([-.1,-.05,0,.05,.1],a["d"])
    vol=np.searchsorted([.6,1.,1.5],a["vol"])
    atr=np.searchsorted([.02,.04,.06],a["atr"])
    momentum=np.searchsorted([-.10,-.03,.03,.10],a["r5"])
    layouts={"date":[],"move_vol":[(move,11),(vol,4)],
      "position":[(market,3),(position,6),(atr,4),(momentum,5)],
      "combined":[(market,3),(move,11),(vol,4),(position,6),(atr,4),(momentum,5)]}
    output=[]
    for name,fields in layouts.items():
        left,right=att(t,y,n,d,fields)
        for j,metric in ((1,"ret"),(2,"win")):
            estimate,_=contrast(left,right,j,h)
            output.append(dict(metric=metric,model=name,n=len(d),treated=int(d.sum()),
                           matched=int(left[:,0].sum()),share=left[:,0].sum()/d.sum(),**estimate))
    if h==20:
        output+=two_way(t,stock,y,d,n,h)
    return [dict(period=period,side=side,horizon=h,pair=key,**i) for i in output]


def check(q,r,side,h,period):
    lo,hi=q.span(period);n=hi-lo-h
    j=H.index(h)
    code=abs(r["code"]);d=code==4
    t=r["t"].astype(int)-lo
    y=side*r["ret"][:,j]
    s=r["s"]
    meta=dict(period=period,side=side,horizon=h)
    known=q.stocks.metadata.to_numpy()[s]
    status=r["marks"]
    bad=q.stocks.symbol.isin(set(v[0] for v in ACTIONS)).to_numpy()
    selected=~bad[s]
    nojump=((status&(1<<(8+j)))==0)
    close=(status&(1<<(j+4*int(side<0))))!=0
    price=(r["entry"]&(BUY|SELL))==(BUY|SELL)
    noflat=(r["flags"]&FLAT)==0
    first=(r["flags"]&FIRST)!=0
    criteria={"none":np.ones(len(d),bool),"no_flat":noflat,"first":first,
        "liquid_close":close&price,"no_actions":selected,"clean":known&nojump&selected&price&close&noflat}
    results=[]
    for title,sel in criteria.items():
        for key,base in [("full_vs_rest",~d),("half_vs_slow",code==3)]:
            results.extend(two_groups(t,y,n,d&sel,base&sel,dict(**meta,variant=title,pair=key)))
    # Local threshold comparisons with pre-set adjacent bands; no threshold is selected.
    ratio=r["ratio"]
    for width in [.05,.10,.20]:
        b=(code>=3)&(ratio>=.5-width)&(ratio<.5+width)
        results.extend(two_groups(t,y,n,d&b,(code==3)&b,
                         dict(**meta,variant=f"near{int(width*100)}",pair="half_vs_slow")))
    # Comparing a first run signal with its own day's sign peers does not require future dates.
    return results


def partitions(q,r,side,h,period):
    lo,hi=q.span(period);n=hi-lo-h
    code=abs(r["code"]);once=code>=3;yes=code==4
    t=r["t"].astype("i4")-lo;y=r["ret"][:,H.index(h)]*side
    ratio=r["ratio"]
    flat=(r["flags"]&FLAT)>0
    keys={"all":yes,"flat":yes&flat,"flat_twice":yes&((r["flags"]&FLAT2)>0),
         "favorable":yes&(r["move"]*side>0),"adverse":yes&(r["move"]*side<0),
         "not_fast":code==3,"earlier_only":code==2}
    bins=[0,.10,.25,.4,.5,.6,.75,1.000001]
    for a,b in zip(bins,bins[1:]):
        keys[f"ratio_{int(a*100)}_{int(b*100)}"]=once&(ratio>=a)&(ratio<b)
    pool=collect(t,y,n)
    out=[]
    for name,mask in keys.items():
        row=collect(t[mask],y[mask],n)
        valid=row[:,0]>0
        mean=safe(row[:,1],row[:,0])
        win=safe(row[:,2],row[:,0])
        peer=safe(pool[:,1]-row[:,1],pool[:,0]-row[:,0])
        stats=hac(mean-peer,max(20,2*h))
        out.append(dict(period=period,side=side,horizon=h,condition=name,n=int(mask.sum()),
               dates=int(valid.sum()),share=mask.sum()/yes.sum(),date_ret=mean[valid].mean(),
               date_win=win[valid].mean(),date_complement=stats["diff"],ret=y[mask].mean(),
               win=(y[mask]>1e-12).mean()))
    return out


def main():
    q=Study();data=events();date=[];tests=[];parts=[]
    for period in ("test","early"):
        for side in SIDES:
            for h in H if period=="test" else [20]:
                r=take(q,data,period,side,h)
                tests.extend(check(q,r,side,h,period))
                parts.extend(partitions(q,r,side,h,period))
                for k in ("full_vs_rest","half_vs_slow"):
                    date.extend(matched(q,r,side,h,period,k))
                del r
                print("done",period,side,h,flush=True)
    m=pd.DataFrame(date)
    save(m,"matching");save(pd.DataFrame(tests),"checks");save(pd.DataFrame(parts),"ratios")
    print(m.query("period=='test' and horizon==20 and metric=='ret'")[
       "side pair model share diff lo hi".split()].round(5).to_string(index=False))


if __name__=="__main__":main()
