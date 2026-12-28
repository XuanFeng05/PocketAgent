"""Does the sign-invariant weakness survive a same-day price or volume match?"""
from force_bench import *
from efi_match import att,two_way
from force_screen import arms


def grids(q,v,x,b):
    board=q.stocks.board.to_numpy(dtype=int)[v["s"]]
    def field(key,bounds):
        return np.searchsorted(bounds,key).astype("i1"),len(bounds)+1
    move=field(v["move"],[-.097,-.07,-.05,-.03,-.02,-.01,-.0025,.0025,.01,.02,.03,.05,.07,.097])
    vol=field(v["vol"],[.60,1.,1.5,2,2.5,3.,5.])
    momentum=field(b["mom"],[-.1,-.03,.03,.1])
    location=field(b["prev_bias"],[-.10,-.05,0,.05,.10])
    atr=field(b["prev_atr"],[.02,.04,.06])
    force=field(abs(x["strength"]),[.25,.50,1.,1.50,2.,3.,5.])
    px=field(abs(b["price"]),[.25,.5,1.,1.5,2.,3.,5.])
    light=[(board,3),move]
    basic=light+[momentum,location,atr]
    return dict(day=[],move=light,path=basic,path_vol=basic+[vol],
          path_force=basic+[force],move_vol=light+[vol],move_force=light+[force],
          path_price=basic+[px],all_price_vol=basic+[px,vol])


def study(q,ev,feat,bm,period,side,h=20):
    lo,hi=q.span(period);n=hi-lo-h
    ok=(ev["t"]>=lo)&(feat["ready"]>0)&clock(ev,side,H.index(h),hi)&(ev["code"]*side>0)
    ix=np.flatnonzero(ok)
    x=feat[ix];v=ev[ix];b=bm[ix]
    t=v["t"].astype(int)-lo;y=v["ret"][:,H.index(h)]
    # Every reported effect below is on subsequent STOCK returns regardless of EFI sign.
    levels=grids(q,v,x,b)
    scores=[]
    for label,arm,options in [
          ("force",x["ext"]==side,["day","move","path","move_vol","path_vol","path_price","all_price_vol"]),
          ("volume",b["shock"]!=0,["day","move","path","move_force","path_force","path_price"]),
          ("price",side*b["price"]>=2.,["day","move","path","path_vol","path_force"])]:
        meta=dict(key=label,period=period,side=side,horizon=h)
        for option in options:
            if period!="test" and option not in ("day","path","path_vol","path_force"):continue
            a,c=att(t,y,n,arm,levels[option])
            for col,metric in [(1,"ret"),(2,"win")]:
                result,_=contrast(a,c,col,h)
                scores.append(dict(**meta,control=option,metric=metric,eligible=int(arm.sum()),
                                    coverage=a[:,0].sum()/arm.sum(),**result))
        if period=="test" and label!="price":
            for result in two_way(t,v["s"],y,arm,n,h):
                scores.append(dict(**meta,control=result["model"],coverage=1.,eligible=int(arm.sum()),**result))
    return scores


def diagnostics(q,ev,feat,bm,period,side):
    lo,hi=q.span(period);h=20;n=hi-lo-h
    valid=(ev["t"]>=lo)&(feat["ready"]>0)&clock(ev,side,H.index(h),hi)
    ix=np.flatnonzero(valid)
    info=arms(ev[ix],feat[ix],side)
    scores=[]
    for key in ("div","price","reclaim","cross","prior","wick"):
        left,right=info[key]
        select=left|right
        d=left[select]
        ids=ix[select];x=feat[ids];v=ev[ids];b=bm[ids]
        if not len(d) or not d.any():continue
        t=v["t"].astype(int)-lo;y=v["ret"][:,H.index(h)]
        meta=dict(key=key,period=period,side=side,horizon=h)
        options=grids(q,v,x,b)
        if key in ("div","price"):
            options["other_div"]=[(x["ppos"] if key=="div" else x["fpos"],2)]
        for option in ["day","move","path","move_vol","path_vol"]+(["other_div"] if "other_div" in options else []):
            if period!="test" and option not in ("day","move","path_vol"):continue
            a,c=att(t,y,n,d,options[option])
            result,_=contrast(a,c,1,h)
            scores.append(dict(**meta,control=option,metric="ret",eligible=int(d.sum()),coverage=a[:,0].sum()/d.sum(),
                               **result))
    return scores


def main():
    q=Study();ev=events();feat=lab();bm=bench();allrows=[]
    for period in ("test","early","late","old"):
        for side in SIDES:
            allrows.extend(study(q,ev,feat,bm,period,side))
            allrows.extend(diagnostics(q,ev,feat,bm,period,side))
            save(pd.DataFrame(allrows),"matched")
            print(period,side,len(allrows),flush=True)
    d=pd.DataFrame(allrows)
    print(d.query("period=='test' and key in ['force','volume'] and metric=='ret'")[
          "side key control coverage diff lo hi".split()].round(5).to_string(index=False))


if __name__=="__main__":main()
