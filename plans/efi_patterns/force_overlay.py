"""Overlay predeclared risk flags on signal clocks without changing positions or pairing."""
from force_clusters import daily
from force_bench import *
from pairing import load_sets
from landmarks import Frame
from efi_data import BAND,OUTSIDE,SELL_BAND,SELL_EXT

def tags(r,x,b,side):
    fresh=b["v_time20"]==0
    volume=b["shock"]>0
    return {"pressure":x["ext"]==side,"volume":volume,"repeat":volume&~fresh,
        "past":~fresh,"past2":b["v_time20"]>=2,"first":fresh&volume,
        "strong":b["vol"]>=3,"below":r["code"]*side>0,
        "efi_shape":r["code"]*side==4}


def obtain(q,sets,ev,f,b):
    # History completeness is checked on the entire calendar, prior to looking at payoffs.
    ids=ev["s"].astype("i4")*q.T+ev["t"]
    assert np.all(np.diff(ids)>0)
    result={}
    for side in SIDES:
        for key in ("original","balanced"):
            z=sets[key][int(side<0)]
            i=np.searchsorted(ids,z)
            i=i[ids[np.minimum(i,len(ids)-1)]==z]
            result[(side,key)]=i[b["complete40"][i]>0]
        # A purely technical trend branch, without EFI as the admission criterion.
        weekly=UP if side>0 else DOWN
        band=(BAND|OUTSIDE) if side>0 else (SELL_BAND|SELL_EXT)
        flags=ev["flags"]
        result[(side,"trend")]=np.flatnonzero(((flags&weekly)>0)&((flags&band)>0)&(b["complete40"]>0))
    return result


def run():
    q=Study();a=events();b=bench();ft=lab();sets=load_sets(True,longer=True)
    groups=obtain(q,sets,a,ft,b)
    rows=[];tips=[];hits=[]
    for side in SIDES:
        for period in ("test","early","late","middle","old","full"):
            lo,hi=q.span(period)
            frame=Frame(q,period,side)
            for name in ("balanced","original","trend"):
                ids=groups[side,name]
                ids=ids[(a["t"][ids]>=lo)&(a["t"][ids]<hi)]
                v=a[ids];x=ft[ids];z=b[ids]
                masks=tags(v,x,z,side)
                keys=v["s"].astype("i4")*q.T+v["t"]
                meta=dict(period=period,side=side,universe=name)
                for key,mask in {"all":np.ones(len(v),bool),**masks}.items():
                    for flag in ([1,0] if key!="all" else [1]):
                        ans=frame.score(keys[mask==flag])
                        hits.append(dict(**meta,key=key,flag=flag,**ans))
                for j,h in enumerate(H):
                    ok=clock(v,side,j,hi)
                    t=v["t"].astype("i4")-lo
                    raw=v["ret"][:,j]
                    for key,mask in {"all":np.ones(len(v),bool),**masks}.items():
                        arms=[]
                        for flag in [1,0]:
                            use=(mask==flag)&ok
                            g=daily(t[use],raw[use],hi-lo-h)
                            arms.append(g)
                            good=g[:,0]>0
                            if not good.any():continue
                            dd=g[good,1:]/g[good,0,None]
                            gross,net=direction(raw[use],side)
                            tips.append(dict(**meta,key=key,flag=flag,horizon=h,n=len(gross),
                                    dates=good.sum(),net=net.mean(),mean=raw[use].mean(),
                                    median=np.median(raw[use]),date_mean=dd[:,0].mean(),
                                    direction_win=(gross>1e-12).mean(),date_loss=dd[:,1].mean(),
                                    loss=(raw[use]<=-.10+1.e-12).mean(),gain=(raw[use]>=.10-1.e-12).mean()))
                        if key=="all":continue
                        for col,label in [(1,"ret"),(2,"loss"),(4,"up")]:
                            e,_=contrast(*arms,col,h)
                            rows.append(dict(**meta,key=key,horizon=h,metric=label,**e))
            print("overlay",side,period,flush=True)
            del frame
    d=pd.DataFrame(rows)
    save(d,"conditional");save(pd.DataFrame(tips),"signal_groups");save(pd.DataFrame(hits),"signal_turns")
    print(d.query("period=='test' and horizon==20 and metric=='ret' and universe=='balanced'")[
      "side key days left_n right_n left right diff lo hi".split()].round(4).to_string(index=False))


if __name__=="__main__":
    run()
