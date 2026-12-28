"""First crossing, waiting in the same episode, de-duplication and historical pivots."""
from efi_events import *
from efi_stats import hac,safe,contrast
from landmarks import Frame


def ix_runs(s,t,code):
    switch=(s[1:]!=s[:-1])|(t[1:]-t[:-1]!=1)|(np.sign(code[1:])!=np.sign(code[:-1]))
    i=np.r_[0,1+np.flatnonzero(switch)]
    stop=np.r_[i[1:],len(s)]
    start=np.repeat(i,stop-i)
    rank=np.arange(len(s))-start+1
    full=np.where(abs(code)==4,np.arange(len(s)),len(s))
    first=np.minimum.reduceat(full,i)
    return i,first,rank


def stats_at(t,y,n):
    return np.stack([np.bincount(t,weights=w,minlength=n) for w in [None,y,y>1.e-12]],axis=1)


def sequence(q,data,period):
    lo,hi=q.span(period);n=hi-lo
    use=(data["t"]>=lo)&(data["t"]<hi)&(data["code"]!=0)
    a=data[use]
    s=a["s"];t=a["t"];code=a["code"]
    i,first,rank=ix_runs(s,t,code)
    # Require a genuine observed opposite or zero on the preceding session for the first-cross test.
    st=state()
    true_start=(t[i]>lo)&(st["code"][s[i],np.maximum(t[i]-1,0)]*code[i]<=0)
    true_start&=(q.bars["flag"][s[i],np.maximum(t[i]-1,0)]&VALID)!=0
    z=s.astype("i4")*q.T+t
    del st
    tests=[];comparison=[];turns=[]
    for side in SIDES:
        frame=Frame(q,period,side)
        sign=code*side>0;full=code*side==4
        have=np.flatnonzero(full)
        # Count every valid trigger for admission. A missed open cannot change the signal clock.
        ix=np.flatnonzero((t>=frame.left)&(t<frame.right)&sign)
        match=frame.match(z[ix])
        hits=match>=0
        for label,mask in [("sign",sign[ix]),("rest",~full[ix]),("rule",full[ix]),
                  ("slow",code[ix]*side==3),("first",rank[ix]==1)]:
            ss=ix[mask];tt=t[ss]-frame.left
            from_day=stats_at(tt,hits[mask].astype(float),frame.width)
            rate=safe(from_day[:,1],from_day[:,0])
            distinct=np.unique(match[mask&hits]).size
            turns.append(dict(period=period,side=side,rule=label,n=len(tt),hits=int(hits[mask].sum()),
                     rate=hits[mask].mean(),date_rate=np.nanmean(rate),independent=distinct,
                     coverage=distinct/frame.n,targets=frame.n))
        aa=stats_at(t[ix][full[ix]]-frame.left,hits[full[ix]].astype(float),frame.width)
        bb=stats_at(t[ix][~full[ix]]-frame.left,hits[~full[ix]].astype(float),frame.width)
        for item in turns:
            if item["period"]==period and item["side"]==side and item["rule"]=="rule":
                e=hac(safe(aa[:,1],aa[:,0])-safe(bb[:,1],bb[:,0]),40)
                item.update({key:e[key] for key in ["diff","se","lo","hi","p"]})
        del frame
        cross=true_start&(code[i]*side>0)
        for j,h in enumerate(H):
            active=clock(a,side,j,hi)
            y=side*a["ret"][:,j]
            ids=np.flatnonzero(sign&active)
            raw=full[ids]
            sel=np.zeros(len(a),bool)
            last=-1000000
            for m,day in zip(have.tolist(),z[have].tolist()):
                if day-last>=h:
                    sel[m]=True;last=day
            groups=[("nonoverlap",sel[ids],~raw),("age3plus",raw&(rank[ids]>=3),(~raw)&(rank[ids]>=3)),
                  ("first_three",raw&(rank[ids]==3),(~raw)&(rank[ids]==3)),
                  ("age4plus",raw&(rank[ids]>=4),(~raw)&(rank[ids]>=4))]
            for k,left,right in groups:
                blocks=[stats_at(t[r]-lo,y[r],n-h) for r in [ids[left],ids[right]]]
                for c,metric in ((1,"ret"),(2,"win")):
                    res,_=contrast(*blocks,c,h)
                    tests.append(dict(period=period,side=side,horizon=h,variant=k,metric=metric,**res))
            # Equal cut date. Compare buying/selling at first valid cross and waiting for the
            # first pattern within the episode. If it never appears the wait stays at zero.
            good=cross&active[i]
            first_ok=first<len(a)
            eligible=good&first_ok
            wait=np.minimum(first,len(a)-1)
            qualified=eligible&((t[wait]-t[i])<h)&(((a["entry"][wait])&(BUY if side==1 else SELL))!=0)
            x0=i[qualified];x1=wait[qualified]
            assert ((s[x0]==s[x1])&(t[x1]>t[x0])&(t[x1]-t[x0]<h)).all()
            first_open=q.flat["op"][z[x0]+1]
            delayed=q.flat["op"][z[x1]+1]
            exit_=q.flat["cl"][z[x0]+h]
            total=stats_at(t[i[good]]-lo,y[i[good]],n-h)
            count=total[:,0]
            moved=-side*(delayed/first_open-1.)
            change=side*(exit_/delayed-1.)
            new=stats_at(t[x0]-lo,change,n-h)
            before=stats_at(t[x0]-lo,y[x0],n-h)
            allowed=before[:,0]>0
            comparison.append(dict(period=period,horizon=h,side=side,crosses=int(good.sum()),
                    waited=len(x0),entry_share=len(x0)/max(1,good.sum()),
                    median_delay=np.median(t[x1]-t[x0]),better=(moved>1.e-12).mean(),
                    median_improvement=np.median(moved),same_old=np.mean(before[allowed,1]/before[allowed,0]),
                    same_new=np.mean(new[allowed,1]/new[allowed,0]),all_old=np.nanmean(safe(total[:,1],count)),
                    with_cash=np.nanmean(safe(new[:,1],count))))
    return tests,comparison,turns


def main():
    q=Study();a=events();checks=[];policy=[];local=[]
    for period in ("test","early","late","old"):
        r,p,l=sequence(q,a,period)
        checks+=r;policy+=p;local+=l
        print(period,len(r),flush=True)
    for key,d in [("paths",checks),("crossing",policy),("pivots",local)]:save(pd.DataFrame(d),key)
    print(pd.DataFrame(policy).query("period=='test' and horizon==20").round(5).to_string(index=False))
    print(pd.DataFrame(local).query("period=='test' and rule in ['rest','rule']").round(5).to_string(index=False))


if __name__=="__main__":main()
