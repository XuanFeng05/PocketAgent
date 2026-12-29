"""Firm characteristics and shocks measured relative to the information available by day t."""
from skills_data import *

def market(P,date,universe):
    a=np.zeros((len(date),4))
    for i,t in enumerate(date):
        eligible=(P["valid"][t-1]>0)&((P["flag"][t]&VALID)!=0)&((P["flag"][t-1]&VALID)!=0)
        r=ratio(P["close"][t]-P["close"][t-1],P["close"][t-1]).clip(-.3,.3)
        for j in range(4):
            k=eligible if j==0 else eligible&(universe==j-1)
            a[i,j]=r[k].mean() if k.any() else a[i,0]
    return a


def characteristics(o,h,l,c,ok,valid,barrier,tech,amt,market_return):
    """All arrays have time on axis zero. Fitted volatility excludes the most recent twenty dates."""
    r=move(c,1).clip(-.3,.3)
    gap=ratio(o-shift(c),shift(c)).clip(-.3,.3)
    intraday=ratio(c-o,o).clip(-.3,.3)
    live=ok&shift(ok)
    v=live.astype(float)
    indices=market_return
    excess=(r-indices)*v
    corr0,beta,noise=corr(r,indices,v,120,20)
    vol_floor=np.maximum(noise,.005)
    market_gap=gap*v
    intra=intraday*v
    eday=excess
    down=((indices<0)&live).astype(float);up=((indices>0)&live).astype(float)
    def prior(z):return shift(total(z,120),5)
    lag1=shift(eday)
    lag5=shift(total(excess,5),5)
    _,capture,_=corr(r,indices,down,120,5)
    volume=tech["vol"].astype(float)
    vol=np.nan_to_num(volume,nan=1.,posinf=1.,neginf=1.).clip(0,10)
    v1=live&shift(live)
    q=(ok&valid)&(total(ok,126)>=100)&(total(live,6)==6)&(total(barrier,141)==0)
    q&=(shift(total(live,120),20)>=100)
    q[:141]=False
    res=(r-beta*indices)*v
    def normal(k):
        return ratio(total(r*v,k)-beta*total(indices*v,k),vol_floor*np.sqrt(k))
    def window(k,lag):
        return ratio(shift(total(r*v,k),lag)-beta*shift(total(indices*v,k),lag),vol_floor*np.sqrt(k))
    f={
        "r1":r,"r5":move(c,5),"r20":move(c,20),"medium":move(shift(c,5),55),
        "momentum":move(shift(c,20),100),"ema":tech["d"],"rsi":tech["rsi"],
        "atr":shift(tech["atr"]),"vol":vol,"liquid":amt,"gap":gap,"intraday":intraday,
        "where":ratio(c-l,h-l),"range":ratio(h-l,c),
        "high60":ratio(c,tail(c,60)),"low60":ratio(c,tail(c,60,False)),
        "volatility5":rms(r*v,5),"vol_change":total(vol,5)/5,
        "beta":beta,"market_corr":corr0,"noise":noise,
        "shock1":normal(1),"shock5":normal(5),"shock20":normal(20),
        "lead60":window(55,5),"lead120":window(100,20),
        "downside":ratio(prior(down*excess),prior(down)),
        "upside":ratio(prior(up*excess),prior(up)),
        "bear_win":ratio(prior(down*(excess>0)),prior(down)),
        "capture":capture,
        "bounce":ratio(prior((lag1<=-.03)*v1*excess),prior((lag1<=-.03)*v1)),
        "auto":corr(eday,lag1,v1.astype(float),120,5)[0],
        "shock_corr":-corr(total(excess,5),lag5,(total(live,10)==10).astype(float),120,5)[0],
        "residual_max":tail(eday,20),"residual_min":tail(eday,20,False),
        "sigma_ratio":ratio(rms(eday,20),vol_floor),
        "overnight20":total(market_gap,20)/20,
        "intraday20":total(intra,20)/20,
        "dry_weak":total((eday<0)*(vol<1),20)/20,
        "positive_5":total(eday>0,5)/5,
        "tail_reversal":np.maximum(0.,-shift(total(eday,3)))*np.maximum(0.,eday)}
    assert list(f)==TAGS
    return q,f


def rank01(d):
    return pd.DataFrame(d).rank(axis=0,method="average",pct=True).fillna(.5).to_numpy()


def build(resume=False):
    P=panel();q=Study();OUT.mkdir(exist_ok=True,parents=True)
    start=q.span("early")[0]
    begin=start-160
    dates=np.arange(begin,q.T)
    board=q.stocks.board.to_numpy()
    m=market(P,dates,board)
    if resume:np.testing.assert_array_equal(load("index"),m)
    else:np.save(OUT/"index.npy",m)
    # Indirection ensures unused rows never consume a full feature vector on disk.
    elig=np.asarray(P["valid"][start:]).astype(bool)
    ii,jj=np.where(elig)
    offsets=np.searchsorted(ii,np.arange(q.T-start+1))
    if resume:
        np.testing.assert_array_equal(load("offsets"),offsets)
        np.testing.assert_array_equal(load("stocks"),jj)
        raw=np.load(OUT/"features.npy",mmap_mode="r+")
        assert raw.shape==(len(ii),len(TAGS))
    else:
        raw=mm("features","<f4",(len(ii),len(TAGS)))
        np.save(OUT/"offsets.npy",offsets)
        np.save(OUT/"stocks.npy",jj.astype("i2"))
    idx=np.cumsum(elig.ravel(),dtype="i4").reshape(elig.shape)-1
    accepted=np.zeros(len(ii),bool)
    ranges=np.load(TURNS/"ranges.npy",mmap_mode="r")
    timer=time.monotonic()
    for s in range(0,q.S,72):
        sl=slice(s,s+72);row=P[begin:,sl].copy()
        ok=(row["flag"]&VALID)>0;valid=(row["valid"]>0);hole=(row["flag"]&BLOCK)>0
        if resume:
            t,k=np.where(elig[:,sl])
            positions=idx[t,s+k]
            if (raw[positions,TAGS.index("liquid")]>=3.e7).all():
                observed=ok&valid&(total(ok,126)>=100)&(total(ok&shift(ok),6)==6)&(total(hole,141)==0)
                observed&=shift(total(ok&shift(ok),120),20)>=100
                accepted[positions]=observed[t+160,k]
                continue
            print("rebuild from",s,flush=True)
            resume=False
        a=q.f[sl,begin:].T.copy()
        b=ranges[sl,begin:,:].transpose(1,0,2).copy()
        observed,f=characteristics(row["open"],b[:,:,1],b[:,:,0],row["close"],ok,valid,hole,
                                    a,row["liq"],m[:,0:1])
        assert np.array_equal(valid[160:],elig[:,sl])
        t,k=np.where(elig[:,sl])
        positions=idx[t,s+k]
        accepted[positions]=observed[t+160,k]
        raw[positions]=np.column_stack([f[name][t+160,k] for name in TAGS])
        if s%720==0:print("feature block",s,round(time.monotonic()-timer,1),flush=True)
    raw.flush()
    np.save(OUT/"ready.npy",accepted)
    save(pd.DataFrame(dict(code=TAGS,label=GLOSS,group=["A"]*len(A)+["B"]*len(B))),"feature_list")
    print("base and ready",len(ii),int(accepted.sum()),flush=True)


if __name__=="__main__":build("--resume" in sys.argv)
