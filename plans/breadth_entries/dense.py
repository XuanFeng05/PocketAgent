"""Daily and event-conditioned stock screens. Construct ALL masks before reading later bars."""
import sys
from engine import Study,OUT,np,pd,dates,HORIZONS,COST,screen,bit,shock,tradable
from market import signals
from pathlib import Path
import os,time


def rank(x,good):
    a=np.zeros_like(good,dtype=float)
    a[good]=pd.Series(np.nan_to_num(x[good],nan=0.)).rank(method="average",pct=True)
    return a


def score_arrays(a,pool):
    """All ranks use only point-in-time, same-date members of the base screen."""
    discount=rank(-a["d"],pool)
    norm=rank(-a["z"],pool)
    rsi=rank(-a["rsi"],pool)
    quiet=rank(-a["vol"],pool)
    strength=rank((1+a["r60"])/(1+a["r5"])-1,pool)
    liq=rank(a["amt"],pool)
    speed=rank(-a["r5"],pool)
    steady=rank(-a["atr"],pool)
    fade=rank((a["c"]-a["l"])/np.maximum(a["h"]-a["l"],1e-9),pool)
    depth=(discount+norm)/2
    return {"discount":discount,"norm":norm,"rsi":rsi,"quiet":quiet,"strength":strength,
            "liq":liq,"speed":speed,"steady":steady,"fade":fade,"depth":depth,
            "pressure":(depth+quiet)/2,"trend":(depth+strength)/2,"blend":(depth+quiet+strength)/3}


def best(score,pool,n):
    """No entry-day or outcome-based backfill; ticker order breaks ties."""
    ids=np.flatnonzero(pool)
    z=np.zeros_like(pool)
    z[ids[np.argsort(-score[ids],kind="stable")[:n]]]=True
    return z


def picks(m,t):
    a=m.bar[t]
    valid=a["valid"]>0
    dip=bit(a,22)
    pool=dip&~shock(a)
    clean=pool&tradable(a)
    # Secondary screens only; the base case does not restrict by price or amount.
    rankpool=clean
    if t<m.cut: # do not change threshold during early validation
        assert (clean==rankpool).all()
    masks=dict(market=valid,dip=dip,base=pool,spike=dip&shock(a),
               normal=clean,tradable=valid&tradable(a),nospike=valid&~shock(a),
               size_free=pool&(a["px"]>=2),low_price=pool&(a["px"]<2),
               thick=pool&(a["amt"]>=1e8),accessible=pool&(a["amt"]>=1e7),
               min_price=pool&(a["px"]>=5),market_main=valid&(m.board==0),
               main=pool&(m.board==0),gem=pool&m.gem,star=pool&m.star,
               just=dip&~bit(m.bar[t-1],22)&(m.bar[t-1]["valid"]>0) if t else np.zeros_like(dip),
               decline=pool&(a["move"]<0),up=pool&(a["move"]>0),
               down5=pool&(a["move"]<-.05),above5=pool&(a["move"]>=-.05),
               red=pool&(a["c"]>a["o"]),stretch=pool&(a["d"]<-.20),
               moderate=pool&(a["d"]>=-.20),trend_up=pool&bit(a,0),
               trend_down=pool&bit(a,1),three=pool&bit(a,30),
               rsi=pool&(a["rsi"]<30),rsi20=pool&(a["rsi"]<20),
               dr=pool&bit(a,30)&(a["rsi"]<30),efi=pool&bit(a,36),
               capitulation=pool&bit(a,40),avoid=pool&~(bit(a,40)|bit(a,50)),
               cashflow=pool&~bit(a,50),dry=pool&(a["vol"]<1),
               panic=pool&(a["vol"]>=1.5),noheavy=pool&(a["vol"]<1.5),
               ebb=pool&(a["vol"]<=.5),dualdry=pool&bit(a,30)&(a["vol"]<1),
               prev=pool&(a["r60"]>a["r5"]),limit=pool&(a["move"]<=-.095),
               nolimit=pool&(a["move"]>-.095),pass20=pool&~bit(a,98),
               highshock=pool&(a["d"]<-.15),new3=pool&bit(a,96))
    scores=score_arrays(a,rankpool)
    for name,v in scores.items():
        k=int(np.ceil(rankpool.sum()*.2))
        masks[name+"_q"]=best(v,rankpool,k)
        masks[name+"_bottom"]=best(-v,rankpool,k)
        masks[name+"_20"]=best(v,rankpool,20)
    return masks


KEYS="n filled marked wins ret market peer daywins neg10 cash carry writeoff strict strict_gap clean_gap clip_gap".split()


def vector(mark):
    ok=mark.ok
    buy=mark.buy
    x=mark.ret
    clipped=x.clip(-.2,.2)
    return np.stack([np.ones(len(x)),buy,ok,(x>0),x,ok*mark.market,mark.peer*ok,
                     ok*mark.win,x<-.1,x,mark.carry,x-(buy&~ok).astype(float),mark.strict,
                     mark.strict*(x-x[mark.strict].mean()),mark.clean*(x-x[mark.clean].mean()),
                     ok*(clipped-clipped[ok].mean())],axis=1)


def process(s,first,last,cap,path):
    m=s.m
    groups=list(picks(m,first))
    outputs=[]
    # Do not restrict candidate dates to market gates when constructing the reference.
    for t in range(first,last):
        if t+5>=cap:break
        z=picks(m,t)
        if list(z)!=groups:raise ValueError("unstable list")
        dense=(s.f.b.iat[t]>=.08 or s.f.a.iat[t]>=.08 or s.f.r.iat[t]>=.15 or
               s.f.alt.iat[t]>=.20 or s.f.ret.iat[t]<-.03 or s.f.inc.iat[t]<=.1 or
               s.f.below.iat[t]>=.8 or s.f.b.iloc[max(0,t-5):t+1].max()>=.20)
        # Ordinary dates still retain all non-ranking conditions.
        if not dense:
            z={k:v for k,v in z.items() if not k.endswith(("_q","_bottom","_20"))}
        masks=np.stack(list(z.values())).astype(float)
        assert (masks[:,m.bar[t]["valid"]==0]==0).all()
        for h in HORIZONS:
            if t+h>=cap:continue
            r=s.mark(t,h)
            vals=masks@vector(r)
            count=vals[:,0]
            n=vals[:,2]
            # Store means (one unit per market window), retaining sample counts.
            with np.errstate(invalid="ignore",divide="ignore"):
                vals[:,3:9]/=n[:,None]
                vals[:,9:12]/=count[:,None]
                vals[:,13]/=vals[:,12]
                nc=masks@r.clean.astype(float)
                vals[:,14]/=nc
                vals[:,15]/=n
            frame=pd.DataFrame(vals,columns=KEYS)
            frame["t"]=t; frame["h"]=h; frame["group"]=list(z)
            outputs.append(frame)
        if os.environ.get("PA_DEADLINE") and time.time()>=float(os.environ["PA_DEADLINE"]):
            raise SystemExit("session deadline")
    s.mark.cache_clear()
    out=pd.concat(outputs,ignore_index=True)
    for key in ["n","filled","marked","strict","t","h"]:
        out[key]=out[key].astype("i4")
    for k in ["cash","carry","writeoff"]:out[k]=out[k].fillna(0.)
    out["edge"]=out.ret-out.market
    out["peeredge"]=out.ret-out.peer
    out["wingap"]=out.wins-out.daywins
    out.to_parquet(path,index=False)


def run():
    s=Study()
    (OUT/"dense").mkdir(exist_ok=True)
    historic="--old" in sys.argv
    a,b=dates(s.m,"old" if historic else "full")
    for yr in range(s.m.dates[a].year,s.m.dates[b-1].year+1):
        first=max(a,s.m.index(str(yr)+"-01-01"))
        last=min(b,s.m.index(str(yr+1)+"-01-01"))
        path=OUT/"dense"/f"{yr}.parquet"
        if "--resume" in sys.argv and path.is_file():continue
        start=time.monotonic()
        process(s,first,last,b,path)
        print(yr,round(time.monotonic()-start,2),flush=True)


if __name__=="__main__":
    run()
